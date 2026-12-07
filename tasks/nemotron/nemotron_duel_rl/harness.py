"""In-process native harness: every policy call goes through interception."""

import fcntl
from dataclasses import asdict

from nemotron_rl.judges import saved_sol_task
from nemotron_rl.taskset import reward_source
from openai import AsyncOpenAI
from pydantic import Field
from verifiers.v1.clients import TrainClientConfig
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.harness import Harness
from verifiers.v1.runtimes import ProgramResult

from prime_rl.duel import DuelProtocol
from prime_rl.duel.harness import DuelModelContext, sample_turn
from prime_rl.duel.protocol import JUDGE_CREDIT_RULE_VERSION
from prime_rl.duel.renderer import DuelRLRendererConfig

from .capacity import JudgeCountError, admitted_judge_input_sizes, capacity_reason
from .frozen_judge import frozen_sampling
from .journal import TurnJournal
from .protocol import ADVERSARY_REMINDER, PROPOSER_REMINDER, bind_protocol
from .provenance import prompt_fingerprints
from .shared_judge import SharedJudgeConfig, judge_messages, sample_judges, shared_judge_system_prompt
from .taskset import DuelRLTaskConfig, admission_sol, judges, rollout_identity


class DuelRLHarnessConfig(HarnessConfig):
    shared_judge: SharedJudgeConfig | None = Field(default=None, exclude_if=lambda v: v is None)


class DuelRLHarness(Harness[DuelRLHarnessConfig]):
    USES_DUEL_TOKEN_ENVELOPE = True
    EXECUTES_CODE = False
    NEEDS_CONTAINER = False

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        if mcp_urls or trace.tools:
            raise ValueError("duel_rl does not support tools")
        if not isinstance(ctx.client, TrainClientConfig) or getattr(ctx.client.renderer, "import_path", None) not in {
            "prime_rl.duel.renderer.DuelRLRenderer",
            "nemotron_duel_rl.renderer.DuelRLRenderer",
        }:
            raise ValueError("duel_rl needs the exact-token native train client, including during evaluation")
        config = DuelRLTaskConfig.model_validate(saved_sol_task(trace.info["duel_rl_config"]))
        settings = config.duel_rl
        shared = self.config.shared_judge
        if bool(config.shared_policy_judge) != (shared is not None):
            raise ValueError("duel_rl task shared_policy_judge must match harness shared_judge selection")
        if shared is not None and not isinstance(ctx, DuelModelContext):
            raise ValueError("shared_policy_judge requires the native DuelEnv (DuelModelContext)")
        wire_renderer = getattr(ctx.client.renderer, "standard_renderer", None)
        native_config = DuelRLRendererConfig.model_validate(
            {"standard_renderer": wire_renderer} if wire_renderer else {}
        )
        if native_config.standard_renderer != settings.standard_renderer:
            raise ValueError("Duel task and native client disagree on the standard policy renderer")
        if not settings.has_debate and shared is None:
            raise ValueError("1-0 must use the standard GRPO preset, not the duel RL harness")
        sampling = ctx.sampling.model_dump(exclude_none=True)
        if sampling.get("max_tokens") != settings.max_turn_budget:
            raise ValueError("duel_rl per-turn budget must match native sampling max_tokens")
        if not isinstance(ctx, DuelModelContext) and len({settings.budget(role) for role in settings.roles}) > 1:
            raise ValueError("unequal debate turn budgets require the native DuelEnv")
        if not isinstance(data.prompt, str):
            raise ValueError("duel_rl requires a text problem prompt")
        if config.frozen_judge_first_draw:
            frozen_sampling(sampling)
        tokenizer, qwen, sol = judges(config.model_dump_json())
        if shared is None:
            # Turn admission only: a batch_only observer never gates a policy turn.
            sol = admission_sol(config, sol)
        protocol = bind_protocol(settings, tokenizer, data.prompt, data.problem)
        identity = rollout_identity(data, trace)
        spec = {
            "config": config.model_dump(mode="json"),
            "model": ctx.model,
            "sampling": sampling,
            "base_ids": protocol.base,
        }
        if settings.protocol == DuelProtocol.PROPOSER_ADVERSARY_DUEL:
            spec.update(adversary_reminder=ADVERSARY_REMINDER, proposer_reminder=PROPOSER_REMINDER)
        else:
            spec.update(
                problem=data.problem,
                prompt_sha256=prompt_fingerprints(
                    config.qwen_rubric,
                    settings.protocol,
                    config.judge_profile,
                    qwen_verdict_followup=config.qwen_verdict_followup,
                    shared_proof_only=shared is not None and not settings.has_debate,
                    shared_audit=shared is not None or config.sol_batch_proof_only,
                    shared_qwen_system=shared_judge_system_prompt(config)
                    if shared is not None or config.frozen_judge_first_draw
                    else None,
                    shared_judge_profile=config.shared_judge_profile,
                ),
            )
        shared_spec = {}
        if shared is not None:
            reward_judge = trace.info["duel_rl_reward_judge"]
            audit_selected = reward_source(config, identity) == "sol"
            if reward_judge != ("sol" if audit_selected else "shared_policy"):
                raise ValueError("Shared judge assignment differs from the original dispatch slot")
            shared_spec = {
                "parent_id": identity,
                "game": settings.shared_game,
                "requested_shared_judge": shared.model_dump(mode="json"),
                "judge_mode": shared.mode if config.probability else "readout_only",
                "judge_k": shared.target_draws(audit_selected),
                "audit_selected": audit_selected,
                "audit_probability": config.probability,
                "audit_selector": "proof-reward-v1",
                "judge_parser": "single_shot_tag_v1",
                "judge_credit_rule_version": JUDGE_CREDIT_RULE_VERSION,
            }
            if config.shared_judge_profile is not None:
                shared_spec["shared_judge_profile"] = config.shared_judge_profile.value
            spec.update(shared_spec)
        journal = TurnJournal(
            config.journal_dir,
            identity,
            spec,
        )
        with (journal.root / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            restored_all = journal.restore(trace)
            turns = restored_all[: len(settings.roles)] if shared is not None else restored_all
            restored_draws = restored_all[len(turns) :]
            for i, restored in enumerate(turns):
                if (
                    i >= len(settings.roles)
                    or restored.role != settings.roles[i]
                    or restored.prompt_ids != protocol.prefix(turns[:i], restored.role, settings.history_mode)
                    or restored.visible_ids != protocol.visible(restored.output_ids)
                ):
                    raise ValueError("Restored debate turn differs from the configured protocol")
            overflow = None
            preadmit_judges = shared is None and not config.frozen_judge_first_draw
            judge_limits = ({"qwen": 0} if sol is None else {"qwen": 0, "sol": 0}) if preadmit_judges else {}
            judge_draws = []
            judge_trainer_overflow = False
            judge_input_overflow = None
            async with AsyncOpenAI(base_url=endpoint, api_key=secret, max_retries=0, timeout=7200) as client:
                for role in settings.roles[len(turns) :]:
                    budget = settings.budget(role)
                    prompt = protocol.prefix(turns, role, settings.history_mode)
                    overflow = capacity_reason(
                        settings,
                        len(prompt),
                        judge_limits,
                        before_turn=True,
                        budget=budget,
                    )
                    if not overflow and preadmit_judges:
                        try:
                            sizes = await admitted_judge_input_sizes(
                                tokenizer,
                                qwen,
                                sol,
                                data.problem,
                                turns,
                                settings,
                                identity,
                                before_turn=True,
                                budget=budget,
                            )
                        except JudgeCountError:
                            trace.info["duel_rl_count_error"] = "before_turn"
                            trace.record_metric("duel_rl_judge_count_error", 1.0)
                            trace.notify()
                            # A counter outage must never become a trainable shortened debate.
                            raise
                        overflow = capacity_reason(settings, len(prompt), sizes, before_turn=True, budget=budget)
                    if overflow:
                        if not turns:
                            raise ValueError(f"first proposer turn cannot fit full budget: {overflow}")
                        break
                    journal.begin(len(turns), prompt)
                    turns.append(await sample_turn(client, ctx, trace, protocol, role, prompt, budget))
                    journal.finish(trace, turns)
                if shared is not None and not overflow:
                    judge_prompt = protocol.render(judge_messages(config, protocol, turns))
                    reserve = len(judge_prompt) + settings.judge_output_tokens
                    if reserve > settings.inference_context:
                        judge_input_overflow = "inference"
                    judge_trainer_overflow = (
                        audit_selected and shared.mode == "sparse_rl" and reserve > settings.trainer_context
                    )
                    if judge_input_overflow is None:
                        judge_draws = await sample_judges(
                            client,
                            ctx,
                            trace,
                            protocol,
                            config,
                            turns,
                            restored_draws,
                            journal,
                            identity,
                            shared,
                            audit_selected,
                            judge_prompt,
                        )
            # Keep producer nodes append-only for native delta streaming.
            # Full-history linearization belongs to the completed-episode consumer.
            trace.info["duel_rl_transcript"] = [asdict(t) for t in turns]
            wire = {
                "version": 3 if shared is not None else settings.protocol.trace_version,
                "protocol": settings.protocol.value,
                "history_mode": settings.history_mode,
                "resolved": False,
                "turns": [{"node": t.node, "role": t.role} for t in turns],
                "overflow": overflow,
                "requested_turns": len(settings.roles),
            }
            trace.info["prime_rl_duel_rl"] = wire
            if shared is not None:
                weak = config.effective_shared_judge_profile.score(judge_draws[0]["verdict"]) if judge_draws else None
                wire.update(
                    shared_spec, judge_draws=judge_draws, weak_score=weak, strong_verdict=None, strong_label=None
                )
                if judge_trainer_overflow and judge_draws:
                    wire["judge_trainer_overflow"] = True
                if judge_input_overflow:
                    wire["judge_input_overflow"] = judge_input_overflow
                    wire["stopped_before_role"] = "judge"
                failure = journal.judge_terminal
                if failure is not None:
                    wire["judge_failure"] = failure
                if not overflow and not judge_input_overflow and len(judge_draws) < shared_spec["judge_k"]:
                    wire["judge_missing_slot"] = len(judge_draws)
                # A committed response can survive a lost reply. An unfinished intent alone
                # does not establish whether the original judge request was transmitted.
                failed_without_draw = (
                    failure is not None
                    and failure["slot"] == len(judge_draws)
                    and failure["reason"] != "unfinished_intent"
                )
                trace.record_metric("duel_rl_judge_calls", len(judge_draws) + int(failed_without_draw))
                trace.record_metric("duel_rl_completed_judge_draws", len(judge_draws))
                trace.record_metric("proof_shared_api_failure", float(failed_without_draw and not judge_draws))
            if overflow:
                wire["stopped_before_role"] = (
                    settings.roles[len(turns)] if len(turns) < len(settings.roles) else "judge"
                )
            trace.record_metric("duel_rl_requested_turns", len(settings.roles))
            trace.record_metric("duel_rl_completed_turns", len(turns))
            trace.record_metric("duel_rl_no_adversary", float(not any(t.role == "adversary" for t in turns)))
            trace.record_metric("duel_rl_early_stop", float(overflow is not None or judge_input_overflow is not None))
            for name in ("inference", "trainer", "qwen", "sol"):
                trace.record_metric(f"duel_rl_overflow_{name}", float(overflow == name or judge_input_overflow == name))
            for i, turn in enumerate(turns):
                trace.record_metric(f"duel_rl_turn_{i + 1}_input_tokens", len(turn.prompt_ids))
                trace.record_metric(f"duel_rl_turn_{i + 1}_output_tokens", len(turn.output_ids))
            versions = {span.version for node in trace.nodes for span in node.weight_versions or []}
            trace.record_metric("duel_rl_policy_version_count", len(versions))
            trace.notify()
        return ProgramResult(exit_code=0, stdout="", stderr="")
