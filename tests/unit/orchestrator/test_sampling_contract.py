import asyncio
import json
import tomllib
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import msgspec
import pytest
import torch
import verifiers.v1 as vf
from openai import AsyncOpenAI
from tokenizers import AddedToken, Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast
from verifiers.v1.clients import TrainClientConfig

from prime_rl.configs.algorithm import FrozenModelConfig
from prime_rl.configs.orchestrator import LoRAConfig, OrchestratorConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.orchestrator.algo.base import connect_frozen_pool, validate_tokenizer_compatibility
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.episodes import UnsupportedEpisodeError
from prime_rl.orchestrator.filters import ZeroAdvantageFilter
from prime_rl.orchestrator.provenance import MIN_POSITIVE_TEMPERATURE_KEY
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.trajectories import materialize_training_data
from prime_rl.orchestrator.types import InflightRollout
from prime_rl.trainer.batch import _make_dummy_batch, packed_samples_into_micro_bs, prepare_sample
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.trainer.rl.loss import compute_loss, setup_rl_loss_fn, shift_tensor_left, shift_tensor_right
from prime_rl.transport import TrainingSample
from prime_rl.utils.client import FrozenRouteChanged, FrozenRouteError, FrozenRouteGuard, StaticInferencePool
from prime_rl.utils.elastic import ElasticInferencePool
from prime_rl.utils.elastic_execution.pool import PolicyMembershipPool
from tests.unit.orchestrator.test_algorithms import _two_turn_rollout
from tests.unit.orchestrator.test_episode_sink import ByteRenderer, _arrival
from tests.unit.orchestrator.test_task_ownership import _dispatcher

FROZEN = {"name": "teacher", "base_url": ["http://teacher/v1"]}
POLICY = "Qwen/Qwen3-4B"
CFG = Path(__file__).resolve().parents[3] / "configs/native/reverse_text_policy.toml"


def _config(kind="grpo", temperature=1.0, *, agent=None):
    algo = {"type": kind}
    if kind == "sft":
        algo["sampling"] = {"source": FROZEN}
    if kind == "opd":
        algo["teacher"] = FROZEN
    return OrchestratorConfig(
        model={"name": POLICY},
        batch_size=2,
        group_size=2,
        max_inflight_rollouts=2,
        algo=algo,
        train={
            "sampling": {"temperature": temperature},
            "env": [{"name": "sink", "env": {"taskset": {"id": "reverse-text"}, "agent": agent or {}}}],
        },
    )


def _sink(cfg):
    envs = TrainEnvs(cfg.train.env, policy_pool=None)
    return TrainSink(
        cfg,
        tokenizer=None,
        renderer=ByteRenderer(),
        train_envs=envs,
        mm_token_type_ids_mapping=None,
        batch_size=2,
        token_batch_size=None,
        pre_filters=[],
        post_filters=[ZeroAdvantageFilter("zero_advantage")],
    )


@pytest.mark.parametrize("kind", ["grpo", "max_rl", "echo", "opd", "opsd", "duel_rl"])
def test_greedy_live_policy_rejected_for_every_loss_route(kind):
    with pytest.raises(ValueError, match="sampling temperature"):
        _config(kind, 0.0)
    with pytest.raises(ValueError, match="sampling temperature"):
        _config(kind, agent={"sampling": {"temperature": 0.0}})


def test_greedy_frozen_labels_and_idle_rank_backward():
    async def collect():
        sink = _sink(_config("sft", 0.0))
        for i in range(2):
            row = _arrival(i)
            row.calls[0].sampling.temperature = 0.0
            batch = await sink.add(row)
        assert len(batch.samples) == 2
        return batch.samples[0]

    wire = asyncio.run(collect())
    assert wire.temperatures == [1.0] * len(wire.token_ids)
    learner_cfg = RLConfig.model_validate(tomllib.loads(CFG.read_text())).trainer
    sample = prepare_sample(msgspec.msgpack.decode(msgspec.msgpack.encode(wire), type=TrainingSample), 32)
    for row, active in [(sample, True), (_make_dummy_batch(sample), False)]:
        loader = SimpleNamespace(multi_run_manager=SimpleNamespace(max_runs=1))
        tensors = DataLoader._micro_batch_to_tensor(loader, row)
        logits = torch.zeros(1, len(row.input_ids), 256, requires_grad=True)
        labels = shift_tensor_left(tensors["input_ids"])
        temp = shift_tensor_left(tensors["temperatures"], pad_value=1)
        logp = (logits / temp.unsqueeze(-1)).log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        loss, _ = compute_loss(
            trainer_logprobs=list(shift_tensor_right(logp)),
            inference_logprobs=list(tensors["inference_logprobs"]),
            ref_logprobs=None,
            advantages=list(tensors["advantages"]),
            loss_mask=list(tensors["loss_mask"]),
            rl_weights=None if row.rl_weights is None else list(tensors["rl_weights"]),
            ce_weights=None if row.ce_weights is None else list(tensors["ce_weights"]),
            ref_kl_weights=None,
            rl_loss_fn=setup_rl_loss_fn(learner_cfg.loss),
            rl_scale=1,
            ce_scale=2,
            ref_kl_scale=1,
        )
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
        assert bool(logits.grad.any()) is active
    sample.temperatures[-1] = 0.0
    with pytest.raises(ValueError, match="finite and positive"):
        DataLoader._micro_batch_to_tensor(loader, sample)


def test_two_calls_and_observation_credit_reach_their_target_rows():
    async def collect():
        sink = _sink(_config("echo"))
        for i in range(2):
            trace = _two_turn_rollout()
            trace.env_name = "sink"
            trace.group_id = _arrival(i).group_id
            trace.calls = [
                vf.ModelCall(node=1, sampling=vf.SamplingConfig(temperature=0.5)),
                vf.ModelCall(node=3, sampling=vf.SamplingConfig(temperature=1.5)),
            ]
            batch = await sink.add(trace)
        return batch

    batch = asyncio.run(collect())
    assert len(batch.samples) == 2
    for wire in batch.samples:
        sample = prepare_sample(wire, 32)
        assert sample.ce_weights == [0, 0, 0, 0, 0.1, 0.1, 0, 0]
        assert sample.rl_weights == [0] * 8
        assert sample.temperatures == [1, 1, 0.5, 0.5, 1, 1, 1.5, 1.5]
        temps = shift_tensor_left(torch.tensor([sample.temperatures]), pad_value=1)
        assert temps.tolist() == [[1, 0.5, 0.5, 1, 1, 1.5, 1.5, 1]]


@pytest.mark.parametrize("loss_type", ["rl", "ce", "ref_kl"])
def test_packed_sequence_first_target_requires_context(loss_type):
    trace = _arrival(0)
    trace.nodes[0].token_ids = []
    trace.nodes[0].mask = []
    with pytest.raises(UnsupportedEpisodeError, match="first physical token must be context"):
        materialize_training_data(trace, action_loss_type=loss_type)

    # Simulate old or third-party wire records that bypassed episode admission.
    wire = TrainingSample(
        token_ids=[11, 12, 13],
        mask=[False, False, True],
        logprobs=[0.0, 0.0, -1.0],
        advantages=[0.0, 0.0, 1.0],
        temperatures=[1.0, 1.0, 1.0],
        env_name="sink",
    )
    samples = [(0, prepare_sample(wire, 32)) for _ in range(2)]
    (packed,) = packed_samples_into_micro_bs(samples, 32, 1, 1, sum)
    loader = SimpleNamespace(multi_run_manager=SimpleNamespace(max_runs=1))
    assert DataLoader._micro_batch_to_tensor(loader, packed)["sequence_lengths"] == [3, 3]
    boundary = packed.sequence_lengths[0]
    if loss_type == "rl":
        packed.loss_mask[boundary] = True
    else:
        weights = [0.0] * len(packed.input_ids)
        weights[boundary] = 1.0
        setattr(packed, f"{loss_type}_weights", weights)
    with pytest.raises(ValueError, match="first target of every packed sequence"):
        DataLoader._micro_batch_to_tensor(loader, packed)


def test_echo_skips_initial_observation_after_empty_sampled_message():
    from tests.unit.orchestrator.test_algorithms import _echo_algorithm

    trace = _two_turn_rollout()
    for node in trace.nodes[:2]:
        node.token_ids = []
        node.mask = []
        node.logprobs = []
        node.is_content = []
    trace.samples = materialize_training_data(trace).samples
    asyncio.run(_echo_algorithm().score_rollout(trace))
    assert trace.samples[0].ce_weights is None


@pytest.mark.parametrize(
    "damage", ["missing", "duplicated", "outside", "prompt", "logprobs", "unknown", "zero", "nonfinite"]
)
def test_missing_or_ambiguous_behavior_is_rejected(damage):
    trace = _arrival(0)
    call = trace.calls[0]
    if damage == "missing":
        trace.calls.clear()
    elif damage == "duplicated":
        trace.calls.append(call)
    elif damage == "outside":
        trace.calls.append(call.model_copy(update={"node": -1}))
    elif damage == "prompt":
        trace.nodes[1].sampled = False
    elif damage == "logprobs":
        trace.nodes[1].logprobs.clear()
    else:
        call.sampling.temperature = {"unknown": None, "zero": 0.0, "nonfinite": float("nan")}[damage]
    with pytest.raises(UnsupportedEpisodeError):
        materialize_training_data(trace, action_loss_type="rl")


@pytest.mark.parametrize("damage", ["matched", "model", "client", "header", "tokenizer", "call", "missing", "default"])
def test_dispatch_verifies_the_actual_training_seat(damage):
    cfg = _config()
    env = TrainEnvs(cfg.train.env, policy_pool=None).get("sink")
    client = TrainClientConfig(base_url="http://policy/v1", renderer_model_name="base")
    trace = _arrival(0)
    trace.agent.config.model = "adapter" if damage != "model" else POLICY
    trace.agent.config.sampling = vf.SamplingConfig(temperature=None if damage == "default" else 1.0)
    trace.agent.config.client = client.model_copy(deep=True)
    trace.calls[0].model = "adapter" if damage != "call" else "other"
    if damage == "missing":
        trace.agent.config.client = None
    if damage == "header":
        trace.agent.config.client.headers["X-route"] = "other"
    if damage == "tokenizer":
        trace.agent.config.client.renderer_model_name = "other"
    if damage == "client":
        trace.agent.config.client.base_url = "http://other/v1"
    episode = vf.WireEpisode(id="test", task=trace.task, traces=[trace], env=vf.EnvInfo(id="fixture"), ok=True)
    env.run_episode = AsyncMock(return_value=episode)
    run = env.run_rollout(client, 0, "adapter", None, task_data={})
    if damage == "matched":
        assert asyncio.run(run).trainable
    else:
        with pytest.raises(UnsupportedEpisodeError):
            asyncio.run(run)


@pytest.mark.parametrize(
    ("host", "answers", "owned", "requested"),
    [
        ("127.0.0.2", (), True, 0.001),
        ("192.0.2.9", (), False, 0.001),
        ("127.0.0.2", (), True, 1.0),
        ("0.0.0.0", (), None, 0.001),
        ("0.0.0.0", (), None, 0.01),
        ("worker.test", ("192.0.2.7", "127.0.0.2"), True, 0.001),
        ("external.test", ("192.0.2.8", "192.0.2.9"), False, 0.001),
        ("localhost", ("127.0.0.1", "::1"), None, 0.001),
        ("localhost", ("127.0.0.1", "::1"), None, 0.01),
    ],
)
def test_call_temperature_reaches_the_equal_weight_learner(monkeypatch, host, answers, owned, requested):
    import socket

    from prime_rl.inference.sglang.protocol import GenerateRequest, build_native_generate
    from prime_rl.orchestrator.utils import setup_policy_inference_pool
    from prime_rl.trainer.rl.loss import complete_token_scores, compute_importance_ratio_and_mismatch_kl

    cfg = _config(temperature=0.7)
    # An IPv4 wildcard accepts 127.0.0.2, including clients selected by DNS.
    scheme = "https" if host.endswith(".test") else "http"
    client_url = f"{scheme}://{host}:8000/v1"
    cfg.model.client.base_url = [client_url]
    cfg.native_policy_urls = [f"{scheme}://127.0.0.1:8000/v1"]
    cfg.local_policy_sockets = [("0.0.0.0", 8000)]
    cfg.local_policy_wildcard_families = {8000: (4,)}
    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    monkeypatch.setattr("renderers.base.create_renderer", lambda *_: None)
    monkeypatch.setattr(
        "psutil.net_if_addrs",
        lambda: {"nic": [SimpleNamespace(family=socket.AF_INET, address="192.0.2.7")]},
    )
    queries = []

    def resolve(name, *args, **kwargs):
        queries.append(name)
        return [
            (socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in answers
        ]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)

    async def collect():
        _, pool = await setup_policy_inference_pool(config=cfg, tokenizer=None)
        try:
            client = await pool.select_train_client({(client_url, None): 0})
            sink = _sink(cfg)
            env = sink.train_envs.get("sink")
            env.sampler.pool = pool
            trace = _arrival(0)
            trace.info[MIN_POSITIVE_TEMPERATURE_KEY] = 0.9  # Untrusted producer metadata.
            trace.agent.config.client = client
            trace.agent.config.model = POLICY
            trace.agent.config.sampling = vf.SamplingConfig(temperature=0.7)
            call = trace.calls[0]
            call.model = POLICY
            call.sampling.temperature = requested  # Per-call override of the dispatched seat.
            request = GenerateRequest(token_ids=[1], sampling_params={"temperature": call.sampling.temperature})
            native = build_native_generate(request, served_model=POLICY, rid="test", weight_version="default")
            served = native["sampling_params"]["temperature"] if owned else call.sampling.temperature
            logits = torch.tensor([[0.0, 0.007], [0.0, 0.007]])
            labels = torch.tensor([0, 1])
            behavior = (logits / served).log_softmax(-1).gather(-1, labels[:, None]).flatten()
            trace.nodes[call.node].logprobs = behavior.tolist()
            episode = vf.WireEpisode(id="test", task=trace.task, traces=[trace], env=vf.EnvInfo(id="fixture"), ok=True)
            env.run_episode = AsyncMock(return_value=episode)
            if owned is None and requested < 0.01:
                with pytest.raises(
                    UnsupportedEpisodeError, match="addresses do not identify a single sampling temperature"
                ):
                    await env.run_rollout(client, 0, POLICY, None, task_data={})
                return
            rollout = await env.run_rollout(client, 0, POLICY, None, task_data={})
            rollout.env_name = "sink"
            await sink.process_rollout(rollout)
            sample = rollout.samples[0]
            mask = torch.tensor(sample.mask)
            effective = torch.tensor(sample.temperatures)[mask]
            assert rollout.agent.config.sampling.temperature == 0.7
            assert rollout.calls[0].sampling.temperature == requested
            assert rollout.info.get(MIN_POSITIVE_TEMPERATURE_KEY) == (0.01 if served != requested else None)
            torch.testing.assert_close(effective, torch.full_like(effective, served))
            output = {"logits": logits[None]}
            complete_token_scores(output, labels[None], effective[None], with_entropy=False)
            _, ratio, _ = compute_importance_ratio_and_mismatch_kl(
                output["logprobs"][0], torch.tensor(sample.logprobs)[mask]
            )
            torch.testing.assert_close(ratio, torch.ones_like(ratio))
        finally:
            await pool.stop()

    asyncio.run(collect())
    assert queries == ([host] if answers else [])


def test_native_sampling_matches_the_bound_interface_and_direct_renderer_root(monkeypatch):
    import socket

    from prime_rl.orchestrator.sampler import native_sampling_route

    monkeypatch.setattr(
        "psutil.net_if_addrs",
        lambda: {"nic": [SimpleNamespace(family=socket.AF_INET, address="192.0.2.7")]},
    )
    native = native_sampling_route(["http://127.0.0.1:8000/v1"], {8000: (4,)})
    assert native("http://192.0.2.7:8000/v1") and native("http://127.0.0.2:8000/")
    for url in (
        "http://192.0.2.8:8000/v1",
        "http://127.0.0.2:9999/v1",
        "http://[::1]:8000/v1",
        "https://127.0.0.2:8000/v1",
        "http://127.0.0.2:8000/custom/v1",
    ):
        assert not native(url), url
    exact = native_sampling_route(["http://127.0.0.1:8000/v1"], {})
    assert exact("http://127.0.0.1:8000/v1") and not exact("http://127.0.0.2:8000/v1")
    tls = native_sampling_route(["https://127.0.0.1:443/v1"], {443: (4,)})
    assert tls("https://192.0.2.7/v1") and tls("https://127.0.0.2/v1")
    assert not any(
        tls(url)
        for url in (
            "http://127.0.0.1:443/v1",
            "https://user@127.0.0.1/v1",
            "https://127.0.0.1/v1?target=other",
            "https://127.0.0.1/v1#other",
            "https://0.0.0.0/v1",
            "https://127.0.0.1:0/v1",
        )
    )
    named = native_sampling_route(["http://infer:8200/v1"], {})
    assert named("http://infer:8200/v1") and not named("http://other:8200/v1")


def test_multihomed_bind_marks_only_its_possible_addresses_ambiguous(monkeypatch):
    import socket

    from prime_rl.orchestrator.sampler import native_sampling_route

    names = []

    def resolve(host, *args, **kwargs):
        names.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ("192.0.2.7", "192.0.2.8")]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    url = "https://worker.test:8443/v1"
    native = native_sampling_route(
        [url], {}, [url, "http://proxy.test:8443/v1", "https://proxy.test:9000/v1"], local_workers=True
    )
    assert native(url) is None
    assert native("https://192.0.2.7:8443/v1") is None
    assert native("https://192.0.2.9:8443/v1") is False
    assert names == ["worker.test"]


@pytest.mark.asyncio
async def test_sglang_localhost_owns_each_uvicorn_socket(monkeypatch):
    import uvicorn
    from starlette.responses import PlainTextResponse

    from prime_rl.configs.algorithm import SamplingConfig
    from prime_rl.orchestrator.sampler import Sampler
    from prime_rl.orchestrator.utils import setup_policy_inference_pool
    from prime_rl.utils.elastic import ServerState

    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    monkeypatch.setattr("renderers.base.create_renderer", lambda *_: None)
    monkeypatch.setattr(ElasticInferencePool, "start", AsyncMock())
    monkeypatch.setattr(ElasticInferencePool, "wait_for_ready", AsyncMock())
    config = uvicorn.Config(PlainTextResponse("native"), host="localhost", port=0, lifespan="off", log_config=None)
    config.load()
    server = uvicorn.Server(config)
    server.lifespan = config.lifespan_class(config)
    await server.startup()
    try:
        sockets = server.servers[0].sockets
        assert sockets
        async with httpx.AsyncClient(trust_env=False) as probe:
            for sock in sockets:
                ip, port = sock.getsockname()[:2]
                route = f"http://{'[' + ip + ']' if ':' in ip else ip}:{port}/v1"
                assert (await probe.get(route)).text == "native"
                settings = dict(
                    model={"name": POLICY},
                    trainer={},
                    weight_broadcast={"type": "nccl"},
                    inference={"backend": "sglang", "server": {"host": "localhost", "port": port}},
                )
                client = {"elastic": {"hostname": "localhost", "port": port}, "router_url": route}
                parent = RLConfig(**settings, orchestrator={"model": {"client": client}})
                with pytest.raises(ValueError, match="independent teacher"):
                    RLConfig(
                        **settings,
                        orchestrator={"algo": {"type": "opd", "teacher": {"name": POLICY, "base_url": [route]}}},
                    )

                cfg = parent.orchestrator
                cfg.native_policy_urls = [parent.inference.local_listener.local_client_url()]
                _, pool = await setup_policy_inference_pool(config=cfg, tokenizer=None)
                try:
                    pool._servers["127.0.0.1"] = ServerState(ip="127.0.0.1", url=route, status="ready")
                    sampled = await pool.select_train_client({(route, None): 0})
                    assert sampled.base_url == route
                    trace = _arrival(0)
                    trace.calls[0].sampling.temperature = 0.001
                    Sampler(SamplingConfig(source="policy"), pool).record_temperature_floor(trace, sampled)
                    assert trace.info[MIN_POSITIVE_TEMPERATURE_KEY] == 0.01
                    with pytest.raises(FrozenRouteError, match="shares a mutable"):
                        FrozenRouteGuard(POLICY, pool).check_urls([route])
                finally:
                    await pool.stop()
    finally:
        await server.shutdown()


def _tokenizer_dir(path, *, change="none"):
    vocab = {"[UNK]": 0, "Paris": 1, "Rome": 2}
    if change == "ids":
        vocab.update(Paris=2, Rome=1)
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.decoder = decoders.ByteLevel() if change == "decoder" else decoders.WordPiece()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tok.add_tokens([AddedToken("extra", lstrip=change == "added")])
    tok.eos_token = "Paris" if change == "special" else "Rome"
    tok.save_pretrained(path)
    return str(path)


@pytest.mark.parametrize("change", ["ids", "added", "special", "decoder", "none"])
def test_tokenizer_identity_covers_physical_tokens(tmp_path, change):
    student = _tokenizer_dir(tmp_path / "student")
    teacher = _tokenizer_dir(tmp_path / "teacher", change=change)
    if change == "none":
        validate_tokenizer_compatibility(student, teacher)
    else:
        with pytest.raises(ValueError, match="incompatible with policy token IDs"):
            validate_tokenizer_compatibility(student, teacher)


@pytest.mark.parametrize("kind", ["opd", "sft"])
def test_frozen_setup_checks_before_contacting_endpoint(tmp_path, kind):
    student = _tokenizer_dir(tmp_path / "student")
    teacher = _tokenizer_dir(tmp_path / "teacher", change="ids")
    cfg = _config(kind)
    algo = cfg.train.env[0].algo
    ref = algo.teacher if kind == "opd" else algo.sampling.source
    ref.tokenizer_name = teacher
    policy = SimpleNamespace(tokenizer_name=student, model_name="adapter", train_clients=[])
    env = TrainEnvs(cfg.train.env, policy_pool=policy, renderer_config=cfg.renderer).get("sink")
    setup = env.algorithm.setup if kind == "opd" else env.sampler.setup
    with pytest.raises(ValueError, match="incompatible with policy token IDs"):
        asyncio.run(setup())


@pytest.mark.parametrize("kind", ["opd", "sft"])
@pytest.mark.parametrize(
    ("model", "url", "lora", "reject"),
    [
        (POLICY, "http://POLICY.example:80/gateway/v1/", None, True),
        (POLICY, "http://policy.example/gateway/tools/../v1", None, True),
        (POLICY, "http://policy.example/%67ateway/%76%31", None, True),
        (POLICY, "http://policy.example/gateway/tools/%2e%2e/v1", None, True),
        (POLICY, "http://policy.example/other%2F..%2Fgateway/v1", None, True),
        (POLICY, "http://policy.example/gateway/v1?tag=replica", None, True),
        (POLICY, "http://policy.example/gateway%3Fteacher/v1", None, False),
        (POLICY, "http://policy.example/gateway%23teacher/v1", None, False),
        (POLICY, "http://policy.example/%2567ateway/v1", None, False),
        (POLICY, "http://policy-direct.example/v1/", None, True),
        (POLICY, "http://LOCALHOST.:8123/v1", None, True),
        (POLICY, "http://127.1:8123/v1", None, True),
        (POLICY, "http://[::ffff:127.0.0.1]:8123/v1", None, True),
        (POLICY, "http://[0:0:0:0:0:0:0:1]:8124/v1", None, True),
        (POLICY, "http://[::1]:8123/v1", None, False),
        ("other-model", "http://localhost:8123/v1", None, False),
        (POLICY, "http://policy.example/other/v1", None, False),
        (POLICY, "http://frozen.example/gateway/v1", None, False),
        ("other-model", "http://policy.example/gateway/v1", None, False),
        ("adapter", "http://policy.example/gateway/v1", "adapter", True),
        (POLICY, "http://policy.example/gateway/v1", "adapter", False),
    ],
)
def test_frozen_pool_matches_mutable_policy_model_and_route(monkeypatch, kind, model, url, lora, reject):
    cfg = _config(kind)
    algo = cfg.train.env[0].algo
    ref = algo.teacher if kind == "opd" else algo.sampling.source
    ref.name = model
    ref.tokenizer_name = POLICY
    ref.base_url = ["http://another-frozen-server.example/v1", url]
    policy = SimpleNamespace(
        model_name=POLICY,
        tokenizer_name=POLICY,
        lora_name=lora,
        train_clients=[
            TrainClientConfig(base_url="http://other-live-server.example/v1"),
            TrainClientConfig(base_url="http://policy.example/gateway/v1"),
            TrainClientConfig(base_url="http://127.0.0.1:8123/v1"),
            TrainClientConfig(base_url="http://localhost:8124/v1"),
        ],
        admin_clients=[SimpleNamespace(base_url="http://policy-direct.example/")],
    )
    connected = AsyncMock(spec=StaticInferencePool)
    connect = AsyncMock(return_value=connected)
    monkeypatch.setattr("prime_rl.utils.client.setup_inference_pool", connect)
    env = TrainEnvs(cfg.train.env, policy_pool=policy, renderer_config=cfg.renderer).get("sink")
    setup = env.algorithm.setup if kind == "opd" else env.sampler.setup
    if reject:
        with pytest.raises(ValueError, match="shares a mutable live policy endpoint"):
            asyncio.run(setup())
        connect.assert_not_awaited()
    else:
        asyncio.run(setup())
        connect.assert_awaited_once()
        connected.wait_for_ready.assert_awaited_once_with(model)


def test_frozen_dns_pool_checks_discovered_route_and_closes_on_overlap(monkeypatch):
    client = TrainClientConfig(base_url="http://10.0.0.1:8000/v1")
    policy = SimpleNamespace(model_name=POLICY, tokenizer_name=POLICY, train_clients=[client], admin_clients=[])
    ref = FrozenModelConfig(name=POLICY, elastic={"hostname": "frozen-service.example"})
    connected = SimpleNamespace(train_clients=[client], wait_for_ready=AsyncMock(), stop=AsyncMock())
    connect = AsyncMock(return_value=connected)
    monkeypatch.setattr("prime_rl.utils.client.setup_inference_pool", connect)
    with pytest.raises(ValueError, match="shares a mutable live policy endpoint"):
        asyncio.run(connect_frozen_pool(ref, policy_pool=policy))
    connected.wait_for_ready.assert_awaited_once_with(POLICY)
    connected.stop.assert_awaited_once()


@pytest.mark.parametrize("router_owner", ["policy", "teacher"])
@pytest.mark.parametrize("same_name", [False, True])
def test_dns_router_requires_distinct_frozen_name(monkeypatch, router_owner, same_name):
    cfg = FrozenModelConfig(
        name=POLICY if same_name else "frozen-alias",
        tokenizer_name=POLICY,
        elastic={"hostname": "frozen-service.example"},
        router_url="http://frozen-router.example/v1" if router_owner == "teacher" else None,
    )
    policy = SimpleNamespace(
        model_name=POLICY,
        tokenizer_name=POLICY,
        router_url="http://policy-router.example/v1" if router_owner == "policy" else None,
    )
    connected = SimpleNamespace(wait_for_ready=AsyncMock(), stop=AsyncMock())
    connect = AsyncMock(return_value=connected)
    monkeypatch.setattr("prime_rl.utils.client.setup_inference_pool", connect)
    if same_name:
        with pytest.raises(FrozenRouteError, match="use a distinct model name"):
            asyncio.run(connect_frozen_pool(cfg, policy_pool=policy))
        connect.assert_not_awaited()
    else:
        assert asyncio.run(connect_frozen_pool(cfg, policy_pool=policy)) is connected


def test_sft_checks_new_direct_route_at_episode_request(monkeypatch):
    cfg = _config("sft")
    source = cfg.train.env[0].algo.sampling.source
    source.name = POLICY
    source.elastic = FrozenModelConfig(name=POLICY, elastic={"hostname": "frozen-service.example"}).elastic
    policy = ElasticInferencePool(FrozenModelConfig(name=POLICY, elastic={"hostname": "policy.example"}), POLICY)
    policy._check_server_health = AsyncMock(return_value=True)
    policy._sync_server_adapter = AsyncMock()
    teacher = ElasticInferencePool(source, POLICY, train_client_type="renderer")
    teacher.wait_for_ready = AsyncMock()
    teacher._check_server_health = AsyncMock(return_value=True)

    async def ready(ip):
        teacher._servers[ip].status = "ready"

    teacher._sync_server_adapter = ready
    monkeypatch.setattr("prime_rl.utils.client.setup_inference_pool", AsyncMock(return_value=teacher))
    env = TrainEnvs(cfg.train.env, policy_pool=policy, renderer_config=cfg.renderer).get("sink")
    env._env_client = SimpleNamespace(run=AsyncMock(return_value="safe"))

    async def check():
        await policy._add_server("10.0.0.1")
        await teacher._add_server("10.0.0.2")
        await env.sampler.setup()
        safe_client = teacher.train_clients[0]
        assert await env.run_episode(safe_client, 1, POLICY, None, task_data={}) == "safe"
        await teacher._add_server("10.0.0.1")
        overlapping = next(c for c in teacher.train_clients if "10.0.0.1" in c.base_url)
        with pytest.raises(UnsupportedEpisodeError, match="shares a mutable live policy endpoint"):
            await env.run_episode(overlapping, 1, POLICY, None, task_data={})
        env._env_client.run.assert_awaited_once()

        async def run_during_claim(**kwargs):
            await policy._add_server(ip)
            await policy._remove_server(ip)
            return "completed episode"

        env._env_client.run.side_effect = run_during_claim
        ip = "10.0.0.3"
        assert await env.run_episode(safe_client, 1, POLICY, None, task_data={}) == "completed episode"
        ip = "10.0.0.2"
        task = asyncio.create_task(env.run_rollout(safe_client, 1, POLICY, None, task_data={}))
        dispatcher = _dispatcher(None, None)
        await dispatcher.acquire(1)
        dispatcher.inflight[task] = InflightRollout("train", "sink", uuid.uuid4(), 0, 1)
        with pytest.raises(FrozenRouteChanged, match="frozen request"):
            await task
        await dispatcher.handle_completed_rollout(task)
        failed = dispatcher.out_q.get_nowait()
        assert failed.has_error and failed.error.type == "FrozenRouteChanged" and failed.num_turns == 0
        assert not policy.frozen_route_claims.watchers
        await policy.stop()
        await teacher.stop()

    asyncio.run(check())


@pytest.mark.parametrize("policy_dns", [False, True])
@pytest.mark.parametrize("bind", ["127.0.0.1", "0.0.0.0"])
def test_discovered_frozen_seat_respects_owned_ipv4_bind(monkeypatch, tmp_path, policy_dns, bind):
    from prime_rl.orchestrator.utils import setup_policy_inference_pool
    from prime_rl.utils.config import cli
    from prime_rl.utils.elastic import ServerState

    algo = {
        "type": "sft",
        "sampling": {"source": {"name": POLICY, "elastic": {"hostname": "frozen.example", "port": 8200}}},
    }
    parent = RLConfig(
        model={"name": POLICY},
        trainer={},
        inference={"server": {"host": bind}, "vllm_extra": {"port": 8200}},
        orchestrator={
            "model": {
                "client": {"elastic": {"hostname": "policy.example"}}
                if policy_dns
                else {"base_url": ["http://proxy.example:8000/v1"]}
            },
            "algo": algo,
            "train": {"env": [{"env": {"taskset": {"id": "reverse-text"}}}]},
        },
    )
    path = tmp_path / "orchestrator.json"
    path.write_text(parent.orchestrator.model_dump_json())
    args = ["@", str(path)]
    args += ["--local-policy-sockets", json.dumps(parent.orchestrator.local_policy_sockets)]
    if families := parent.orchestrator.local_policy_wildcard_families:
        args += ["--local-policy-wildcard-families", json.dumps(families)]
    child = cli(OrchestratorConfig, args=args)
    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    monkeypatch.setattr("renderers.base.create_renderer", lambda *_: None)
    monkeypatch.setattr(ElasticInferencePool, "start", AsyncMock())
    monkeypatch.setattr(ElasticInferencePool, "wait_for_ready", AsyncMock())

    async def check():
        _, policy = await setup_policy_inference_pool(config=child, tokenizer=None)
        source = child.train.env[0].algo.sampling.source
        teacher = await connect_frozen_pool(source, policy_pool=policy)
        for ip in ("10.0.0.2", "127.0.1.1", "127.0.0.1"):
            teacher._servers[ip] = ServerState(ip=ip, url=f"http://{ip}:8200", status="ready")
            route = next(client for client in teacher.train_clients if ip in client.base_url)
            if ip == "127.0.0.1" or (bind == "0.0.0.0" and ip == "127.0.1.1"):
                with pytest.raises(FrozenRouteError, match="shares a mutable"):
                    teacher.frozen_route_guard.check_client(route)
            else:
                teacher.frozen_route_guard.check_client(route)
        await teacher.stop()
        await policy.stop()

    asyncio.run(check())


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("worker_bind", ["0.0.0.0", "::"])
def test_stock_slurm_checks_numeric_frozen_worker_once_per_allocated_host(monkeypatch, overlap, worker_bind):
    import socket

    from prime_rl.orchestrator.utils import setup_policy_inference_pool

    target = "192.0.2.10" if overlap else "192.0.2.20"
    cfg = OrchestratorConfig(
        model={
            "name": POLICY,
            "client": {
                "base_url": ["http://policy-node:8000/v1"],
                "admin_base_url": ["http://policy-node:8100/v1", "http://policy-node:8101/v1"],
            },
        },
        tokenizer={"name": POLICY},
        fixed_policy_node="trainer-node",
        fixed_worker_binds={1: [(worker_bind, None)]},
        algo={"type": "opd", "teacher": {"name": POLICY, "elastic": {"hostname": "frozen-service"}}},
    )
    lookups = []

    def resolve(host, port, *, type):
        assert host == "policy-node"
        lookups.append(host)
        return [
            (socket.AF_INET, type, 0, "", ("192.0.2.10", 0)),
            (socket.AF_INET6, type, 0, "", ("2001:db8::10", 0, 0, 0)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr("renderers.base.create_renderer", lambda *_: None)
    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    monkeypatch.setattr(
        "prime_rl.orchestrator.utils.setup_inference_pool",
        AsyncMock(
            return_value=SimpleNamespace(
                tokenizer_name=POLICY,
                model_name=POLICY,
                train_clients=[],
                admin_clients=[],
            )
        ),
    )
    connected = SimpleNamespace(train_clients=[], wait_for_ready=AsyncMock(), stop=AsyncMock())
    monkeypatch.setattr("prime_rl.utils.client.setup_inference_pool", AsyncMock(return_value=connected))

    async def check():
        _, policy = await setup_policy_inference_pool(config=cfg, tokenizer=None)
        frozen = await connect_frozen_pool(cfg.algo.teacher, policy_pool=policy)
        client = TrainClientConfig(base_url=f"http://{target}:8101/v1")
        if overlap:
            with pytest.raises(FrozenRouteError, match="shares a mutable"):
                frozen.frozen_route_guard.check_client(client)
        else:
            frozen.frozen_route_guard.check_client(client)
        ipv6_route = ["http://[2001:db8::10]:8101/v1"]
        if worker_bind == "::":
            with pytest.raises(FrozenRouteError, match="shares a mutable"):
                frozen.frozen_route_guard.check_urls(ipv6_route)
        else:
            frozen.frozen_route_guard.check_urls(ipv6_route)
        assert lookups == ["policy-node"]

    asyncio.run(check())


def test_stock_slurm_requires_address_evidence_for_known_worker(monkeypatch):
    import socket

    from prime_rl.configs.inference_backend import resolve_allocated_policy_urls

    def unavailable(*args, **kwargs):
        raise socket.gaierror("no DNS answer")

    monkeypatch.setattr(socket, "getaddrinfo", unavailable)
    with pytest.raises(ValueError, match="Could not resolve allocated policy listener"):
        resolve_allocated_policy_urls({"http://policy-node:8100/v1": 4})


def test_opd_checks_selected_prefill_after_policy_membership_changes(monkeypatch):
    config = FrozenModelConfig(name=POLICY, base_url=["http://teacher-1.example/v1", "http://teacher-2.example/v1"])
    policy = SimpleNamespace(
        model_name=POLICY, tokenizer_name=POLICY, train_clients=[], admin_clients=[], serving_route_revision=0
    )
    teacher = StaticInferencePool(config, POLICY)
    teacher.wait_for_ready = AsyncMock()
    score = AsyncMock(return_value=httpx.Response(200, json={"prompt_logprobs": [None]}))
    monkeypatch.setattr("prime_rl.utils.client.setup_inference_pool", AsyncMock(return_value=teacher))
    monkeypatch.setattr(AsyncOpenAI, "post", score)

    async def check():
        await connect_frozen_pool(config, policy_pool=policy)
        assert await teacher.score([1]) == [0.0]
        policy.admin_clients = [SimpleNamespace(base_url="http://teacher-2.example/")]
        policy.serving_route_revision += 1
        with pytest.raises(FrozenRouteError, match="shares a mutable live policy endpoint"):
            await teacher.score([1])
        score.assert_awaited_once()
        await teacher.stop()

    asyncio.run(check())


def test_managed_policy_warming_endpoint_invalidates_route_snapshot(tmp_path):
    policy = PolicyMembershipPool({"term": 1, "generation": 2, "control_dir": tmp_path}, POLICY, None)
    guard = FrozenRouteGuard(POLICY, policy)
    endpoint = TrainClientConfig(base_url="http://warming.example/v1")
    guard.check_client(endpoint)
    policy.endpoints["not-yet-routable"] = SimpleNamespace(train_clients=[endpoint], admin_clients=[])
    assert not policy.train_clients
    with pytest.raises(FrozenRouteError, match="shares a mutable live policy endpoint"):
        guard.check_client(endpoint)


def test_policy_pool_knows_mutable_lora_alias_before_first_publication(monkeypatch):
    from prime_rl.orchestrator.utils import setup_policy_inference_pool

    cfg = _config()
    cfg.model.lora = LoRAConfig(name="adapter")
    policy = SimpleNamespace(model_name=POLICY)
    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    monkeypatch.setattr("renderers.base.create_renderer", lambda *_: None)
    monkeypatch.setattr("prime_rl.orchestrator.utils.setup_inference_pool", AsyncMock(return_value=policy))
    asyncio.run(setup_policy_inference_pool(config=cfg, tokenizer=None))
    assert policy.model_name == POLICY
    assert policy.lora_name == "adapter"


@pytest.mark.parametrize("branch_filter", [False, True])
def test_echo_credits_each_selected_physical_observation_token_once(branch_filter):
    from tests.unit.orchestrator.test_algorithms import _echo_algorithm

    trace = _two_turn_rollout()
    trace.nodes.append(trace.nodes[-1].model_copy(deep=True))
    trace.samples = materialize_training_data(trace).samples

    def filter_fn(_):
        return [[i != 4 for i in range(8)], [True] * 8]

    asyncio.run(_echo_algorithm(filter_fn=filter_fn if branch_filter else None).score_rollout(trace))
    first, second = [s.ce_weights or [0] * len(s.token_ids) for s in trace.samples]
    assert first[4:6] == ([0.0, 0.1] if branch_filter else [0.1, 0.1])
    assert second[4:6] == ([0.1, 0.0] if branch_filter else [0.0, 0.0])


def test_ordinary_rl_checks_distinct_actor_and_learner_artifacts(tmp_path):
    from prime_rl.orchestrator.utils import setup_policy_inference_pool

    raw = tomllib.loads(CFG.read_text())
    raw["trainer"]["tokenizer"] = {"name": _tokenizer_dir(tmp_path / "learner")}
    raw["orchestrator"]["tokenizer"] = {"name": _tokenizer_dir(tmp_path / "sampling", change="ids")}
    cfg = RLConfig.model_validate(raw).orchestrator
    assert cfg.train.env[0].algo.type == "grpo"
    assert cfg.learner_tokenizer_name == str(tmp_path / "learner")
    with pytest.raises(ValueError, match="incompatible with policy token IDs"):
        asyncio.run(setup_policy_inference_pool(config=cfg, tokenizer=None))


def test_opd_compares_tempered_student_with_unit_temperature_teacher():
    from prime_rl.trainer.rl.loss import LossInputs, ref_kl_loss_fn

    rollout = _arrival(0)
    rollout.calls[0].sampling.temperature = 0.7
    sample = materialize_training_data(rollout, action_loss_type="ref_kl").samples[0]
    temperatures = torch.tensor(sample.temperatures)[torch.tensor(sample.mask)]
    # Evaluate two possible next-token actions under fixed teacher and student logits.
    logits = torch.tensor([0.0, 1.0], requires_grad=True)
    student = (logits / temperatures[0]).log_softmax(0)
    teacher = logits.detach().log_softmax(0)
    for i in range(2):
        values = student[i : i + 1]
        result = ref_kl_loss_fn(
            LossInputs(values, values.detach(), teacher[i : i + 1], torch.zeros(1), torch.tensor([True]))
        )
        assert result.metrics["ref_kl"].item() == pytest.approx((teacher[i] - student[i]).item())
        assert result.metrics["ref_kl"].item() != 0.0
        result.loss.backward(retain_graph=True)
    assert torch.isfinite(logits.grad).all()


def test_mixed_seat_config_can_train_with_its_own_temperature():
    from verifiers.v1.envs.user_sim.env import UserSimEnvConfig

    two_seats = UserSimEnvConfig(
        id="user-sim",
        taskset={"id": "reverse-text"},
        assistant={"sampling": {"temperature": 0.5}},
        user={"model": "frozen-user"},
    )
    config = OrchestratorConfig(
        model={"name": POLICY},
        batch_size=2,
        group_size=2,
        max_inflight_rollouts=2,
        train={"sampling": {"temperature": 0.0}, "env": [{"name": "sink", "env": two_seats}]},
    )
    assert config.train.env[0].env.assistant.sampling.temperature == 0.5


def test_pinned_client_conflict_fails_before_dispatch():
    override = TrainClientConfig(base_url="http://other/v1")
    cfg = _config(agent={"client": override.model_dump()})
    env = TrainEnvs(cfg.train.env, policy_pool=None).get("sink")
    env.run_episode = AsyncMock()
    with pytest.raises(UnsupportedEpisodeError, match="override"):
        asyncio.run(env.run_rollout(TrainClientConfig(base_url="http://policy/v1"), 0, POLICY, None, task_data={}))
    env.run_episode.assert_not_awaited()


def test_same_declared_frozen_tokenizer_needs_no_lookup(monkeypatch):
    def unexpected(_):
        raise AssertionError("same source was loaded twice")

    monkeypatch.setattr("renderers.base.load_tokenizer", unexpected)
    validate_tokenizer_compatibility("shared-artifact", "shared-artifact")
