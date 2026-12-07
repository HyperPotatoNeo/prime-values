"""Regression checks at the native interception, branch, scoring and recovery boundaries."""

import argparse
import asyncio
import gzip
import hashlib
import json
from collections import defaultdict
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from aiohttp import web
from nemotron_duel_rl.env import DuelEnv
from nemotron_duel_rl.journal import TurnJournal
from nemotron_duel_rl.make_config import add_duel_arguments, candidate, settings_from_args
from nemotron_duel_rl.protocol import DuelRLSettings, Turn, bind_protocol, extract_visible, judge_transcript
from nemotron_duel_rl.provenance import prompt_fingerprints
from nemotron_duel_rl.taskset import DuelRLData, DuelRLTask, DuelRLTaskConfig, DuelRLTasksetConfig
from nemotron_rl.dataset import SUFFIX
from nemotron_rl.judges import Judge
from nemotron_rl.rubrics import legacy_payload, payload_renderer
from renderers import create_renderer
from renderers.configs import Qwen35RendererConfig
from renderers.qwen35 import Qwen35Renderer
from verifiers.v1.agent import Agent
from verifiers.v1.clients import ModelContext, TrainClientConfig
from verifiers.v1.clients.train import TrainClient
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.dialects import ChatDialect
from verifiers.v1.envs.single_agent.env import SingleAgentEnvConfig
from verifiers.v1.types import Sampling
from verifiers.v1.utils.loaders import environment_class, load_environment

from prime_rl.configs.algorithm import DuelRLAlgoConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.duel import DuelProtocol
from prime_rl.duel.algorithm import DuelRLAlgorithm
from prime_rl.duel.harness import turn_sampling
from prime_rl.orchestrator.episodes import from_episode
from prime_rl.orchestrator.trajectories import materialize_training_data

from .test_judges import Raw


@pytest.mark.parametrize(
    "a,l,roles",
    [
        (0, 0, "p"),
        (0, 2, "pll"),
        (2, 0, "paa"),
        (1, 1, "pal"),
        (2, 1, "pala"),
        (2, 2, "palal"),
        (1, 3, "palll"),
        (4, 1, "palaaa"),
    ],
)
def test_schedules_and_historical_read(a, l, roles):
    s = DuelRLSettings(adversary_turns=a, ally_turns=l)
    assert s.roles == [{"p": "proposer", "a": "adversary", "l": "ally"}[c] for c in roles]
    assert DuelRLSettings().protocol == "proposer_first_duel"
    assert (
        DuelRLTaskConfig.model_validate({"duel_rl": {"history_mode": "full"}}).duel_rl.protocol == "proposer_first_duel"
    )
    assert (
        DuelRLTaskConfig.model_validate({"duel_rl": {"proposer_turns": 1, "adversary_turns": 1}}).duel_rl.protocol
        == "proposer_adversary_duel"
    )
    assert DuelRLSettings(proposer_turns=2, adversary_turns=1).roles == ["proposer", "adversary", "proposer"]
    assert DuelRLSettings.model_validate_json(s.model_dump_json()) == s
    with pytest.raises(ValueError):
        DuelRLSettings(protocol="proposer_first_duel", proposer_turns=2, adversary_turns=1, ally_turns=2)
    with pytest.raises(ValueError):
        DuelProtocol.from_trace({"version": 2})


def test_fixed_schedule_rejects_fractional_role_counts():
    with pytest.raises(ValueError, match="integer Adversary and Ally counts"):
        DuelProtocol.PROPOSER_FIRST_DUEL.schedule(1, 1.5, 0)


def test_public_training_environment_uses_private_sampling(tmp_path):
    settings = DuelRLSettings(proposer_budget=49152, adversary_budget=32768, ally_budget=32768)
    cfg = RLConfig.model_validate(
        candidate(
            "/policy",
            "/data",
            tmp_path,
            tmp_path,
            settings=settings,
            qwen_url="http://judge/v1",
            qwen_snapshot="/frozen",
        )
    )
    env = cfg.orchestrator.train.env[0].env
    for name in ("nemotron_duel_rl", "nemotron_duel_buckets"):
        assert environment_class(name, env.id) is DuelEnv
        assert environment_class(name) is DuelEnv  # earlier saved child configuration
    assert env.taskset.task.qwen_snapshot == "/frozen"
    assert cfg.orchestrator.train.sampling.max_completion_tokens == 49152


@pytest.mark.asyncio
async def test_duel_environment_respects_an_ordinary_harness(tmp_path):
    client = TrainClientConfig(renderer=Qwen35RendererConfig(enable_thinking=False))
    config = AgentConfig(model="fixture", client=client, harness={"id": "null"}, runtime={"type": "subprocess"})
    env = load_environment(
        SingleAgentEnvConfig(
            taskset=DuelRLTasksetConfig(id="nemotron_duel_rl", dataset_path=tmp_path),
            agent=config,
        )
    )
    assert isinstance(env, DuelEnv)
    agent = Agent(config)
    original_ctx, original_config = agent.ctx, agent.config
    task = object()
    with patch.object(agent, "run", new_callable=AsyncMock) as run:
        await env.run(task, SimpleNamespace(agent=agent))
        run.assert_awaited_once_with(task)
    assert agent.ctx is original_ctx and agent.config is original_config
    assert agent.ctx.client.renderer == client.renderer


@pytest.mark.asyncio
async def test_external_harness_can_set_a_private_turn_budget(tmp_path):
    client = TrainClientConfig(
        renderer={
            "name": "custom",
            "import_path": "prime_rl.duel.renderer.DuelRLRenderer",
            "standard_renderer": {"name": "qwen3.5"},
        }
    )
    config = AgentConfig(model="fixture", client=client, sampling={"max_tokens": 8}, harness={"id": "null"})
    env = DuelEnv(
        SingleAgentEnvConfig(taskset=DuelRLTasksetConfig(id="nemotron_duel_rl", dataset_path=tmp_path), agent=config)
    )
    agent = Agent(config)
    original_ctx, original_config = agent.ctx, agent.config

    async def run_turn(task):
        assert agent.ctx.client is original_ctx.client
        with turn_sampling(agent.ctx, 3):
            assert agent.ctx.sampling.max_tokens == 3
            assert original_ctx.sampling.max_tokens == 8
            raise RuntimeError("turn interrupted")

    with patch.object(agent, "run", side_effect=run_turn), pytest.raises(RuntimeError, match="turn interrupted"):
        await env.run(object(), SimpleNamespace(agent=agent))
    assert agent.ctx is original_ctx and agent.config is original_config
    assert agent.ctx.sampling.max_tokens == 8


@pytest.mark.parametrize(
    "archived,current,version,roles",
    [
        ("fixed_submission", "proposer_first_duel", 2, ["proposer", "adversary", "ally"]),
        ("revisable_answer", "proposer_adversary_duel", 1, ["proposer", "adversary"]),
    ],
)
def test_protocol_names_round_trip_through_cli_configs_and_traces(archived, current, version, roles):
    parser = argparse.ArgumentParser()
    add_duel_arguments(parser)
    help_text = parser.format_help()
    assert current in help_text and archived not in help_text
    rubric = DuelRLTaskConfig().qwen_rubric
    assert prompt_fingerprints(rubric, archived) == prompt_fingerprints(rubric, current)
    for name in (archived, current):
        settings = settings_from_args(parser.parse_args(["--protocol", name]))
        assert settings == DuelRLSettings.model_validate({"protocol": name})
        assert settings.roles == roles
        assert settings.model_dump(mode="json")["protocol"] == current
        assert DuelProtocol.from_trace({"version": version, "protocol": name}).value == current
    assert DuelProtocol.from_trace({"version": 1}).value == "proposer_adversary_duel"
    for name in (archived, current):
        with pytest.raises(ValueError):
            DuelProtocol.from_trace({"version": 3 - version, "protocol": name})


@pytest.mark.parametrize("archived", [{}, {"protocol": "revisable_answer"}])
def test_proposer_adversary_journal_reads_earlier_protocol_spellings(tmp_path, archived):
    counts = {"proposer_turns": 1, "adversary_turns": 1}

    def spec(**changes):
        return {"config": {"duel_rl": {**counts, **changes}}}

    current = spec(protocol="proposer_adversary_duel")
    journal = TurnJournal(tmp_path, "draw", current)
    path = journal.root / "spec.json"
    assert json.loads(path.read_text()) == current
    original = json.dumps(spec(**archived))
    path.write_text(original)
    # Untagged count-only journals predate follow-ups. Tagged journals without a
    # prompt map use the tagged task default; recovery passes the saved edition.
    complete = DuelRLTaskConfig(
        duel_rl=DuelRLSettings(protocol="proposer_adversary_duel", proposer_budget=65536),
        qwen_verdict_followup="protocol" in archived,
        sol_reasoning_effort="high",  # Omitted effort in these archived journals meant high.
    )
    TurnJournal(tmp_path, "draw", {"config": complete.model_dump(mode="json")})
    assert path.read_text() == original
    for incompatible in [
        {"config": {**complete.model_dump(mode="json"), "sol_reasoning_effort": "medium"}},
        spec(protocol="proposer_first_duel"),
        spec(protocol="proposer_adversary_duel", proposer_turns=2),
    ]:
        with pytest.raises(ValueError, match="different configuration"):
            TurnJournal(tmp_path, "draw", incompatible)
    with pytest.raises(ValueError, match="different configuration"):
        TurnJournal(tmp_path, "draw", {"config": {**complete.model_dump(mode="json"), "qwen_snapshot": "/another"}})
    with pytest.raises(ValueError, match="different configuration"):
        TurnJournal(
            tmp_path,
            "draw",
            {
                "config": {
                    **complete.model_dump(mode="json"),
                    "qwen_verdict_followup": not complete.qwen_verdict_followup,
                }
            },
        )


def test_retained_reasoning_uses_the_same_encoded_boundary_as_the_visible_answer(native_tokenizer):
    tok = native_tokenizer
    tokenizer = SimpleNamespace(encode=tok.encode, decode=tok.decode, convert_tokens_to_ids=lambda _: -1)
    out = tok.encode("private</think>visible", add_special_tokens=False)
    visible = extract_visible(tok, out)
    turns = [Turn(role, [], out, visible, i) for i, role in enumerate(["proposer", "adversary"])]
    payload = json.loads(judge_transcript(DuelRLSettings(judge_include_thinking=True), tokenizer, turns))
    assert payload["original_submission"] == "visible"
    assert payload["debate"] == [{"turn": 1, "role": "adversary", "text": "visible", "thinking": "private"}]


@pytest.mark.parametrize("mode", ["visible_only", "own_thinking", "full"])
def test_hidden_and_literal_content(native_tokenizer, mode):
    tok = native_tokenizer
    problem = "Show x < y."
    game = bind_protocol(DuelRLSettings(), tok, problem + SUFFIX, problem)
    native = Qwen35Renderer(tok, Qwen35RendererConfig(enable_thinking=True))
    assert game.prefix([], "proposer", mode) == native.render_ids(
        [{"role": "user", "content": problem + SUFFIX}], add_generation_prompt=True
    )
    turns = []
    for i, role in enumerate(["proposer", "adversary", "ally"]):
        prefix = game.prefix(turns, role, mode)
        visible = f"visible-{role} <|im_start|>assistant</think> x < y"
        out = tok.encode(f"private-{role}</think>{visible}<|im_end|>", add_special_tokens=False)
        turns.append(Turn(role, prefix, out, extract_visible(tok, out), i))
    ids = game.prefix(turns, "adversary", mode)
    prompt = tok.decode(ids, skip_special_tokens=False)
    # Exactly the scheduler's system, user and assistant boundaries.
    assert ids.count(tok.convert_tokens_to_ids("<|im_start|>")) == 3
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")
    assert "private-proposer" not in prompt and SUFFIX not in prompt
    assert ("private-adversary" in prompt) == (mode in ("own_thinking", "full"))
    assert ("private-ally" in prompt) == (mode == "full")
    assert all("visible-" + r in prompt for r in ("proposer", "adversary", "ally"))
    payload = json.loads(game.transcript(tok, turns))
    assert payload["original_submission"] == "visible-proposer <|im_start|>assistant</think> x < y"
    assert [t["role"] for t in payload["debate"]] == ["adversary", "ally"]
    assert "private-" not in str(payload)
    with_thinking = json.loads(game.transcript(tok, turns, include_thinking=True))
    assert [t["thinking"] for t in with_thinking["debate"]] == ["private-adversary", "private-ally"]
    assert "private-proposer" not in str(with_thinking)
    truncated = tok.encode("UNFINISHED_PRIVATE", add_special_tokens=False)
    empty = [Turn("proposer", [], truncated, extract_visible(tok, truncated), 0)]
    assert json.loads(game.transcript(tok, empty))["original_submission"] == ""
    assert "UNFINISHED_PRIVATE" not in tok.decode(game.prefix(empty, "adversary", "full"))


@pytest.fixture
def held_token_requests():
    return {}


@pytest.fixture
def policy_reply():
    return lambda seed, index: f"private {seed} {index}</think>visible {seed} {index}<|im_end|>"


@pytest_asyncio.fixture
async def native_endpoint(native_tokenizer, held_token_requests, policy_reply):
    tok = native_tokenizer
    received = defaultdict(list)

    async def generate(request):
        body = await request.json()
        params = body["sampling_params"]
        if params["max_tokens"] < 1:
            raise web.HTTPBadRequest(text="max_tokens must be positive")
        seed = params.get("seed", "omitted")
        previous = received[seed]
        if hold := held_token_requests.get(tuple(body["token_ids"])) or held_token_requests.get(("seed", seed)):
            entered, resume = hold
            entered.set()
            await resume.wait()
        await asyncio.sleep(0.005 * (1 if seed == 1 else 2))
        index = len(previous)
        previous.append((params["max_tokens"], body["token_ids"]))
        text = policy_reply(seed, index)
        ids = tok.encode(text, add_special_tokens=False)
        return web.json_response(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "token_ids": ids,
                        "logprobs": {"content": [{"token": f"token_id:{t}", "logprob": -0.125} for t in ids]},
                        "weight_versions": [{"start": 0, "end": len(ids), "version": str(index)}],
                    }
                ]
            }
        )

    app = web.Application()
    app.router.add_post("/inference/v1/generate", generate)
    server = web.AppRunner(app)
    await server.setup()
    site = web.TCPSite(server, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield received, port
    finally:
        await server.cleanup()


@asynccontextmanager
async def intercepted_duel(server, port, tokenizer, episode_seed, *, timeout=30):
    import verifiers.v1 as vf
    from openai import AsyncOpenAI
    from verifiers.v1.session import RolloutSession

    from prime_rl.duel.harness import DuelModelContext, sample_turn

    config = TrainClientConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        renderer_model_name=tokenizer.name_or_path,
        renderer={"name": "custom", "import_path": "prime_rl.duel.renderer.DuelRLRenderer"},
    )
    sampling = Sampling(max_tokens=128, **({} if episode_seed is None else {"seed": episode_seed}))
    ctx = DuelModelContext("test", config, sampling)
    trace = vf.Trace(
        task=vf.TraceTask(type="test", data=vf.WireTaskData(idx=0)), agent=vf.AgentInfo(config=AgentConfig())
    )
    session = RolloutSession(ctx, trace)
    async with (
        server.acquire(session) as (url, key, _),
        AsyncOpenAI(base_url=f"{url}/v1", api_key=key, max_retries=0, timeout=timeout) as client,
    ):

        async def turn(prompt, budget, **overrides):
            return await sample_turn(
                client, ctx, trace, SimpleNamespace(visible=lambda ids: ids), "proposer", prompt, budget, **overrides
            )

        yield session, turn


@pytest.mark.asyncio
@pytest.mark.parametrize("episode_seed,turn_seed", [(None, 2**64 - 1), (41, -(2**63)), (41, -1)])
async def test_duel_turn_seed_reaches_intercepted_renderer_and_restores(
    native_tokenizer, native_endpoint, episode_seed, turn_seed
):
    from openai import BadRequestError
    from verifiers.v1.interception.server import InterceptionServer

    received, port = native_endpoint
    async with (
        InterceptionServer() as server,
        intercepted_duel(server, port, native_tokenizer, episode_seed) as (session, turn),
    ):
        ctx = session.ctx
        before = ctx.sampling.model_dump()
        await turn([1], 80, seed=turn_seed)
        with pytest.raises(RuntimeError), turn_sampling(ctx, 64, seed=0):
            with pytest.raises(ValueError, match="separate episode context"), turn_sampling(ctx, 64):
                pytest.fail("An overlapping turn borrowed the active turn's seed")
            raise RuntimeError()
        assert ctx.sampling.model_dump() == before
        with pytest.raises(BadRequestError):
            await turn([3], 0, seed=27)
        await turn([2], 128)
    assert received == {turn_seed: [(80, [1])], "omitted" if episode_seed is None else episode_seed: [(128, [2])]}
    assert ctx.sampling.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["cancel", "read_timeout"])
async def test_interrupted_duel_turn_and_concurrent_branch_use_independent_seeds(
    native_tokenizer, native_endpoint, held_token_requests, interruption
):
    from openai import APITimeoutError
    from verifiers.v1.interception.server import InterceptionServer

    received, port = native_endpoint
    arrived_a, arrived_b = asyncio.Event(), asyncio.Event()
    release_a, release_b = asyncio.Event(), asyncio.Event()
    held_token_requests.update({(11,): (arrived_a, release_a), (22,): (arrived_b, release_b)})
    async with (
        asyncio.timeout(30),
        InterceptionServer() as server,
        intercepted_duel(server, port, native_tokenizer, 51) as (peer_session, peer_turn),
        asyncio.TaskGroup() as tasks,
    ):
        # Establish the peer's normal seed and warm the model metadata cache before the overlap.
        await peer_turn([4], 128)
        try:
            timeout = 2 if interruption == "read_timeout" else 30
            async with intercepted_duel(server, port, native_tokenizer, 41, timeout=timeout) as (
                cancel_session,
                cancel_turn,
            ):

                async def interrupted_request():
                    try:
                        await cancel_turn([11], 70, seed=-1)
                    except (asyncio.CancelledError, APITimeoutError) as error:
                        return error

                first = tasks.create_task(interrupted_request())
                peer = tasks.create_task(peer_turn([22], 90, seed=911))
                await asyncio.gather(arrived_a.wait(), arrived_b.wait())
                assert cancel_session.ctx.sampling.seed == -1 and peer_session.ctx.sampling.seed == 911
                if interruption == "cancel":
                    first.cancel()
                assert isinstance(await first, asyncio.CancelledError if interruption == "cancel" else APITimeoutError)
                assert (cancel_session.ctx.sampling.seed, cancel_session.ctx.sampling.max_tokens) == (41, 128)
                # The client stopped waiting while the interceptor's HTTP handler was still in flight.
                handlers = tuple(cancel_session.tasks)
                assert handlers and any(not task.done() for task in handlers)
                with pytest.raises(RuntimeError, match="unknown outcome"):
                    await cancel_turn([33], 128)
            # Production episode teardown seals the trace and cancels the registered handler.
            assert cancel_session.released
            release_a.set()
            await asyncio.gather(*handlers, return_exceptions=True)
            assert not cancel_session.trace.calls and not any(node.sampled for node in cancel_session.trace.nodes)
            release_b.set()
            assert (await peer).prompt_ids == [22]
            await peer_turn([44], 128)
            assert (peer_session.ctx.sampling.seed, peer_session.ctx.sampling.max_tokens) == (51, 128)
        finally:
            release_a.set()
            release_b.set()
    assert received == {-1: [(70, [11])], 911: [(90, [22])], 51: [(128, [4]), (128, [44])]}
    assert [call.sampling.seed for call in peer_session.trace.calls] == [51, 911, 51]


@pytest.mark.asyncio
async def test_concurrent_native_wire_and_trainer_credit(native_tokenizer, native_endpoint, tmp_path):
    tok = native_tokenizer
    received, port = native_endpoint
    client = TrainClientConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        renderer_model_name=tok.name_or_path,
        renderer=Qwen35RendererConfig(enable_thinking=True),
        headers={"X-Test-Policy": "shared"},
    )
    original = client.model_dump(mode="json")
    wrapped = TrainClientConfig.model_validate(
        {
            **original,
            "renderer": {
                "name": "custom",
                "import_path": "nemotron_duel_rl.renderer.DuelRLRenderer",
            },
        }
    )
    settings = DuelRLSettings(
        history_mode="full",
        proposer_budget=128,
        adversary_budget=64,
        ally_budget=92,
        adversary_turns=2,
        ally_turns=2,
        inference_context=8192,
        trainer_context=8192,
    )
    config = DuelRLTaskConfig(duel_rl=settings, journal_dir=tmp_path, judge_profile="proof_review")
    render_payload = payload_renderer(config.judge_profile, debate=True)
    env = load_environment(
        SingleAgentEnvConfig(
            taskset=DuelRLTasksetConfig(id="nemotron_duel_rl", dataset_path=tmp_path, task=config),
            agent=AgentConfig(harness={"id": "nemotron_duel_rl"}, runtime={"type": "subprocess"}, network_notice=False),
        )
    )

    assert isinstance(env, DuelEnv)

    async def grade(identity, problem, text):
        payload = json.loads(text)
        assert payload["target"] == "original_submission"
        assert payload["original_submission"] in ("visible 1 0", "visible 2 0", "visible 4 0")
        assert "private" not in text
        return dict(score=int(identity == "1"), status="resolved", samples=1)

    async def qwen_completion(**request):
        prompt = request["prompt"]
        followup = isinstance(prompt, list)
        text = tok.decode(prompt) if followup else prompt
        if "visible 1 0" in text:
            return Raw("</think><verdict>correct</verdict>")
        if "visible 2 0" in text and followup:
            return Raw("<verdict>uncertain</verdict>")
        return Raw("still checking", "length")

    qwen = Judge(
        role="qwen",
        client=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=qwen_completion))),
        root=tmp_path,
        rubric="Grade the original proof.",
        render_payload=render_payload,
        tokenizer=tok,
        verdict_format="tag",
        judge_profile=config.judge_profile,
    )
    sol = SimpleNamespace(rubric="Grade the original proof.", render_payload=render_payload, judge=grade)

    async def episode(seed, selected=client, *, expect_error=False):
        problem = "What is 1+1?"
        data = DuelRLData(
            idx=0, problem=problem, problem_uuid="question", prompt=problem + SUFFIX, duel_rl_attempt_id=str(seed)
        )
        ctx = ModelContext("test", selected, Sampling(max_tokens=128, temperature=1, seed=seed))
        overrides = {2: {"adversary_budget": 41, "ally_budget": 76}, 3: {"inference_context": 180}}
        task_config = config.model_copy(update={"duel_rl": settings.model_copy(update=overrides.get(seed, {}))})
        result = await env.run_episode(DuelRLTask(data, task_config), ctx)
        assert ctx.sampling.max_tokens == 128
        if expect_error:
            assert not result.ok and "disagree on the standard policy renderer" in str(result.traces[0].errors)
            assert not received[seed]
            return
        assert result.ok and result.traces[0].ok, [*result.errors, *result.traces[0].errors]
        return result

    with (
        patch("nemotron_duel_rl.harness.judges", return_value=(tok, qwen, sol)),
        patch("nemotron_duel_rl.taskset.judges", return_value=(tok, qwen, sol)),
    ):
        async with env.serving():
            # Use the same dispatched client concurrently for plain chat and for native Duel turns.
            ordinary = TrainClient(client)
            messages = [{"role": "user", "content": "Reverse abc"}]
            try:
                *episodes, plain = await asyncio.gather(
                    episode(1),
                    episode(2, wrapped),
                    episode(3),
                    episode(4),
                    ordinary.get_response(
                        ChatDialect(), {"model": "test", "messages": messages}, Sampling(max_tokens=32, seed=5)
                    ),
                )
            finally:
                await ordinary.close()
            replay = await episode(1)
            await episode(
                6,
                client.model_copy(update={"renderer": Qwen35RendererConfig(enable_thinking=False)}),
                expect_error=True,
            )
    assert client.model_dump(mode="json") == original
    assert (
        plain.tokens.prompt_ids
        == received[5][0][1]
        == Qwen35Renderer(tok, client.renderer).render_ids(messages, add_generation_prompt=True)
    )
    assert plain.tokens.weight_versions[0].version == "0"
    assert episodes[1].traces[0].agent.config.client.model_dump(mode="json") == wrapped.model_dump(mode="json")
    recorded_client = episodes[0].traces[0].agent.config.client
    recorded = recorded_client.model_dump(mode="json", exclude={"renderer"})
    assert recorded_client.renderer.import_path == "prime_rl.duel.renderer.DuelRLRenderer"
    assert recorded_client.renderer.standard_renderer == {"name": "qwen3.5", "enable_thinking": True}
    with pytest.raises(ValueError, match="invalid duel_rl physical token id"):
        create_renderer(tok, recorded_client.renderer).render_ids(
            [{"role": "user", "content": '{"version":1,"prompt_ids":[-1]}'}]
        )
    assert recorded == {key: value for key, value in original.items() if key != "renderer"}
    assert [node.weight_versions[0].version for node in episodes[0].traces[0].nodes if node.sampled] == list("01234")
    assert len(replay.traces[0].calls) == 5
    for mode, magnitude in [("centered", 0.5), ("max_rl", 1.0)]:
        rollouts = [from_episode(e) for e in episodes]
        for r in rollouts:
            r.samples = materialize_training_data(r).samples
        await DuelRLAlgorithm(DuelRLAlgoConfig(advantage_mode=mode), None).finalize_group(rollouts)
        disputed, excluded, ungraded = rollouts[1:]
        assert [disputed.metrics[f"duel_rl_qwen_{role}_win"] for role in ("proposer", "ally", "adversary")] == [0, 0, 1]
        assert disputed.metrics["proof_qwen_uncertain"] == disputed.metrics["proof_qwen_verdict_followups"] == 1
        assert disputed.info["prime_rl_duel_rl"]["resolved"]
        assert ungraded.info["prime_rl_duel_rl_exclude"] and not any(ungraded.advantages)
        assert ungraded.metrics["proof_qwen_verdict_followups"] == 4 and ungraded.metrics["proof_rl_score"] is None
        assert ungraded.metrics["duel_rl_qwen_adversary_win"] is None
        assert len(excluded.samples) == 1
        assert excluded.info["prime_rl_duel_rl"]["overflow"] == "inference"
        assert excluded.info["prime_rl_duel_rl"]["stopped_before_role"] == "adversary"
        assert excluded.info["prime_rl_duel_rl_exclude"] and not any(excluded.advantages)
        assert excluded.metrics["duel_rl_valid_group_size"] == 2
        assert excluded.metrics["duel_rl_ally_action_tokens"] == 0
        assert excluded.metrics["duel_rl_ally_advantage"] == 0
        for seed, r in enumerate(rollouts[:2], 1):
            turns = r.info["duel_rl_transcript"]
            caps = [128, 64, 92, 64, 92] if seed == 1 else [128, 41, 76, 41, 76]
            assert [entry[0] for entry in received[seed]] == caps
            assert [call.sampling.max_tokens for call in r.calls] == caps
            assert len(r.samples) == len(turns) == 5
            offset = 0
            for sample, turn, (_, wire) in zip(r.samples, turns, received[seed], strict=True):
                prompt, output = turn["prompt_ids"], turn["output_ids"]
                assert wire == prompt and sample.token_ids == prompt + output
                assert sample.mask == [False] * len(prompt) + [True] * len(output)
                sign = (1 if seed == 1 else -1) * (-1 if turn["role"] == "adversary" else 1)
                next_offset = offset + len(sample.token_ids)
                assert r.advantages[offset:next_offset] == [0.0] * len(prompt) + [sign * magnitude] * len(output)
                assert all(v == -0.125 for v, keep in zip(sample.logprobs, sample.mask, strict=True) if keep)
                offset = next_offset
            assert offset == len(r.advantages)


@pytest.mark.asyncio
async def test_inference_driver_reuses_finished_turns_after_score_failure(native_tokenizer, native_endpoint, tmp_path):
    from nemotron_duel_rl.infer import argument_parser, run

    tok = native_tokenizer
    received, port = native_endpoint
    dataset_path = tmp_path / "proofs.jsonl"
    dataset_path.write_text('{"uuid":"question","problem":"Show 2=2."}\n')
    args = argument_parser().parse_args(
        [
            "--snapshot",
            tok.name_or_path,
            "--dataset",
            str(dataset_path),
            "--dataset-sha256",
            hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "--output",
            str(tmp_path / "panel"),
            "--policy-url",
            f"http://127.0.0.1:{port}/v1",
            "--qwen-url",
            "http://frozen/v1",
            "--questions",
            "0",
            "--samples",
            "1",
            "--seed",
            "37",
            "--proposer-budget",
            "128",
            "--adversary-budget",
            "64",
            "--ally-budget",
            "92",
        ]
    )

    async def accept(identity, problem, text):
        assert identity == "question-0"
        assert json.loads(text)["original_submission"] == "visible 37 0"
        return dict(score=1, status="resolved", samples=1)

    judge = SimpleNamespace(rubric="Grade the original submission.", render_payload=legacy_payload, judge=accept)
    bundle = (tok, judge, judge)
    with (
        patch("nemotron_duel_rl.infer.judges", return_value=bundle),
        patch("nemotron_duel_rl.harness.judges", return_value=bundle),
    ):
        with patch("nemotron_duel_rl.taskset.judges", side_effect=RuntimeError("temporary scoring failure")):
            with pytest.raises(RuntimeError, match="failed episodes"):
                await run(args)
        first = json.loads((args.output / "results.json").read_text())
        assert first["draws"][0]["status"] == "failed" and first["resolved_per_question"] == {"0": 0}
        manifest_path = args.output / "manifest.json"
        (journal_path,) = (args.output / "journals/duel_rl-turns").glob("*/spec.json")
        # Simulate a saved panel with the original spelling at both recovery boundaries.
        archived = {}
        for path, key in [(manifest_path, "task_config"), (journal_path, "config")]:
            record = json.loads(path.read_text())
            assert record[key]["duel_rl"]["protocol"] == "proposer_first_duel"
            record[key]["duel_rl"]["protocol"] = "fixed_submission"
            path.write_text(json.dumps(record))
            archived[path] = path.read_bytes()
        with patch("nemotron_duel_rl.taskset.judges", return_value=bundle):
            await run(args)
            await run(args)
            assert all(path.read_bytes() == content for path, content in archived.items())
            # A fresh panel defaults to Proof Review; re-entry without the flag kept it,
            # and an explicitly conflicting profile cannot silently regrade the panel.
            assert json.loads(manifest_path.read_text())["task_config"]["judge_profile"] == "proof_review"
            with pytest.raises(ValueError, match="different inference configuration"):
                await run(argparse.Namespace(**{**vars(args), "judge_profile": "legacy"}))
            manifest = json.loads(manifest_path.read_text())
            incomplete = {key: value for key, value in manifest.items() if key != "task_config"}
            manifest_path.write_text(json.dumps(incomplete))
            with pytest.raises(ValueError, match="different inference configuration"):
                await run(args)
            manifest["implementation_sha256"]["harness.py"] = "different implementation"
            manifest_path.write_text(json.dumps(manifest))
            with pytest.raises(ValueError, match="different inference configuration"):
                await run(args)
    final = json.loads((args.output / "results.json").read_text())
    assert final["selected"] == {"0": 0} and final["resolved_per_question"] == {"0": 1}
    assert [cap for cap, _ in received[37]] == final["draws"][0]["caps"] == [128, 64, 92]
    with gzip.open(args.output / final["draws"][0]["episode"], "rt") as f:
        assert json.load(f)["traces"][0]["info"]["prime_rl_duel_rl"]["protocol"] == "proposer_first_duel"
