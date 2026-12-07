"""Ordinary single-policy updates with shared prompt tokens and independent supervision."""

import asyncio
import inspect
import os
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig

from prime_rl.configs.shared import FileSystemTransportConfig
from prime_rl.configs.trainer import (
    ActivationCheckpointConfig,
    CompileConfig,
    DefaultLossConfig,
    TrainerConfig,
)
from prime_rl.trainer.model import _patch_qwen3_5_linear_attn_varlen, apply_ac, forward, policy_prefix_geometry
from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
from prime_rl.trainer.packed_prefix import PrefixModelGeometry, policy_prefix_layout
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.trainer.rl.loss import (
    compute_loss,
    setup_rl_loss_fn,
    shift_tensor_left,
    shift_tensor_right,
    split_token_stream,
)
from prime_rl.trainer.rl.normalization import global_policy_batch_counts
from prime_rl.trainer.runs import setup_multi_run_manager
from prime_rl.trainer.token_tiled_linear import apply_token_tiled_linears
from prime_rl.trainer.world import reset_world
from prime_rl.transport.filesystem import FileSystemTrainingBatchSender
from prime_rl.transport.types import TrainingBatch, TrainingSample
from prime_rl.utils.vlm import get_language_model

TINY_GEOMETRY = PrefixModelGeometry(conv_width=4, state_bytes_across_layers=2 * 4 * 4 * 4)


def sample(prefix, suffix_index, member):
    ids = prefix + [25 + suffix_index] * (15 + suffix_index)
    n = len(ids)
    mask = [False] * (n - 3) + [True] * 3
    weights = [0.0] * (n - 3) + [1.0, 0.0, 0.5]
    temperatures = [1.0] * (n - 4) + [0.7 + member / 10] * 4
    # The first action following the shared prefix has distinct temperature and signed credit.
    mask[len(prefix)] = True
    weights[len(prefix)] = 1.0
    temperatures[len(prefix)] = 0.6 if suffix_index == 0 else 1.4
    credit = (1 if member % 2 else -1) * (1 + member / 8)
    return TrainingSample(
        token_ids=ids,
        mask=mask,
        logprobs=[-3.5] * n,
        temperatures=temperatures,
        advantages=[credit] * n,
        rl_weights=weights,
        env_name="math",
    )


def tiny_policy(composite, monkeypatch):
    # The pinned HF dependency may detect FLA on a machine with only CPUs available to this test.
    for name in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):
        monkeypatch.setattr(hf, name, inspect.unwrap(getattr(hf, name)))
    _patch_qwen3_5_linear_attn_varlen()
    torch.manual_seed(15)
    config = Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        layer_types=["linear_attention", "full_attention"],
        use_cache=False,
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    if composite:
        model = hf.Qwen3_5ForConditionalGeneration(
            Qwen3_5Config(
                text_config=config.to_dict(),
                vision_config=dict(depth=1, hidden_size=16, intermediate_size=24, num_heads=2, out_hidden_size=16),
                tie_word_embeddings=True,
                attn_implementation="eager",
            )
        )
    else:
        model = hf.Qwen3_5ForCausalLM(config)
    model.train()
    language_model = get_language_model(model)
    inject_prime_lm_head(model, chunk_size=1024)
    apply_token_tiled_linears(language_model)
    language_model._prime_stable_packing = True
    apply_ac(model, ActivationCheckpointConfig())
    return model


def test_loaded_policy_capabilities(monkeypatch):
    model = tiny_policy(False, monkeypatch)
    cfg = TrainerConfig.model_validate(
        {
            "data": {"binary_prefix": {"max_logical_tokens": 172032}},
            "model": {"impl": "hf", "compile": None, "qwen3_5_stable_packing": True},
        }
    )
    dims = SimpleNamespace(cp_enabled=False, ep_enabled=False, pp=1)
    text = get_language_model(model).config

    def width():
        return policy_prefix_geometry(model, cfg, dims)

    assert width() is None  # This CPU model uses native eager attention.
    monkeypatch.setattr(text, "_attn_implementation", "flash_attention_4")
    assert width() == replace(TINY_GEOMETRY, fork_alignment=64)
    for owner, field, value in [
        (model, "training", False),
        (text, "attention_dropout", 0.1),
        (text, "rope_parameters", None),
        (text, "rope_parameters", {}),
        (text, "rope_parameters", {"rope_type": "dynamic"}),
        (cfg.model, "compile", CompileConfig()),
        (cfg, "enable_token_export", True),
        (cfg, "enable_router_replay", True),
        (cfg, "max_concurrent_runs", 2),
        (dims, "cp_enabled", True),
        (dims, "ep_enabled", True),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(owner, field, value)
            assert width() is None
    # A normal pretrained HF policy can compute gradients without changing its saved module mode.
    model.eval()
    assert width() is None
    assert policy_prefix_geometry(model, cfg, dims, auto_binary=True) == replace(TINY_GEOMETRY, fork_alignment=64)
    with torch.no_grad():
        assert policy_prefix_geometry(model, cfg, dims, auto_binary=True) is None
    with monkeypatch.context() as patch:
        patch.setattr(text, "attention_dropout", 0.1)
        assert policy_prefix_geometry(model, cfg, dims, auto_binary=True) is None
    from prime_rl.configs.trainer import EMAKLConfig, ReinforceLossConfig, ScoreCenteringConfig

    cfg.data.judge_prefix_sharing = True
    with monkeypatch.context() as patch:
        patch.setattr(cfg, "loss", ReinforceLossConfig(ema_kl=EMAKLConfig(coefficient=0.2)))
        assert policy_prefix_geometry(model, cfg, dims, judge=True) == replace(TINY_GEOMETRY, fork_alignment=64)
        with patch.context() as centering:
            centering.setattr(cfg.loss, "score_centering", ScoreCenteringConfig())
            assert policy_prefix_geometry(model, cfg, dims, judge=True) is None
        patch.setattr(dims, "pp", 2)
        assert policy_prefix_geometry(model, cfg, dims, judge=True) is None
    model.train()
    # The other stable-packing candidate can compile the decoder inside its activation-checkpoint wrapper.
    # This must also fall back when runtime wrappers differ from the saved config.
    get_language_model(model).layers[0]._checkpoint_wrapped_module.compile(backend="eager")
    assert width() is None


def predict(policy, tokens, positions, labels, temperatures, layout=None):
    return forward(policy, tokens, positions, labels=labels, temperature=temperatures, prefix_layout=layout)


def policy_loss(batch, logprobs, scales, *, separate=False):
    from prime_rl.trainer.binary_batch import preserve_record_shift, record_operands

    binary = batch.get("binary_prefix")
    lengths = batch["sequence_lengths"]
    fields = {
        name: split_token_stream(batch[name], lengths)
        for name in (
            "inference_logprobs",
            "ref_logprobs",
            "advantages",
            "loss_mask",
            "rl_weights",
            "ce_weights",
            "ref_kl_weights",
        )
    }
    fields["trainer_logprobs"] = split_token_stream(
        preserve_record_shift(shift_tensor_right, logprobs, binary), lengths
    )
    losses = [
        compute_loss(
            **operands,
            rl_loss_fn=setup_rl_loss_fn(DefaultLossConfig()),
            rl_scale=scales[0],
            ce_scale=scales[1],
            ref_kl_scale=scales[2],
        )[0]
        for operands in record_operands(fields, binary)
    ]
    return losses if separate else sum(losses)


def _wide_binary_rank(rank, path, training):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from prime_rl.trainer.binary_batch import (
        BinaryPrefixBudget,
        BinaryStep,
        fuse_rank_records,
        policy_prediction_targets,
        preserve_record_shift,
    )

    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    reset_world()
    dist.init_process_group("gloo", init_method=(path / "binary-rendezvous").as_uri(), rank=rank, world_size=2)
    try:
        model = tiny_policy(True, pytest.MonkeyPatch()).train(training)
        ref = deepcopy(model)
        language = get_language_model(model)
        mesh = init_device_mesh("cpu", (2,))
        for layer in language.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        old_opt = torch.optim.AdamW(ref.parameters(), lr=2e-4)
        for m, o in [(model, opt), (ref, old_opt)]:
            for pp in m.parameters():
                pp.grad = torch.full_like(pp, 0.005)
            o.step()
            o.zero_grad(set_to_none=True)
        prefixes = [[1 + i % 13 for i in range(522)], [14 + i % 10 for i in range(532)]]
        tracks = [sample(prefix, j, 2 * idx + j) for idx, prefix in enumerate(prefixes) for j in range(2)]
        budget = BinaryPrefixBudget(620, 1150, 16, 4, 512 * 1024)
        setup_multi_run_manager(path, 1, torch.device("cpu"))
        loader = DataLoader(path, 1, 2, 620, 1, sum, FileSystemTransportConfig(), binary_budget=budget)
        if rank == 0:
            asyncio.run(
                FileSystemTrainingBatchSender(path / "run_default").send(TrainingBatch(examples=tracks, step=1))
            )
        loader.wait_for_batch()
        rows = loader.get_batch()
        assert len(rows) == 2 and all(r["input_ids"].numel() <= 620 for r in rows)
        decisions = fuse_rank_records(rows, budget, device="cpu")
        assert len(decisions) == 1 and isinstance(decisions[0], BinaryStep)
        step = decisions[0].materialize()
        assert step["run_step"] == 1 and step["run_id"] == "run_default"
        plan = step["binary_prefix"]
        scales, _, _ = global_policy_batch_counts(rows, device="cpu", group=None, cp_size=1)
        layout = policy_prefix_layout(step, model_geometry=TINY_GEOMETRY, device="cpu")
        observed = []

        def capture(_, args):
            observed.append(args[0].numel())

        hook = language.embed_tokens.register_forward_pre_hook(capture)
        x = step["input_ids"]
        labels, temperatures = policy_prediction_targets(x, step["temperatures"], plan)
        assert torch.equal(
            temperatures, torch.cat([shift_tensor_left(r["temperatures"], pad_value=1) for r in rows], 1)
        )
        assert torch.equal(labels, torch.cat([shift_tensor_left(r["input_ids"]) for r in rows], 1))
        out = predict(model, x, step["position_ids"], labels, temperatures, layout)
        hook.remove()
        assert observed == [x.numel() - plan.shared] and x.numel() > 620 and observed[0] <= 620
        ref_scores, physical_losses = [], []
        for row in rows:
            pred = predict(
                ref,
                row["input_ids"],
                row["position_ids"],
                shift_tensor_left(row["input_ids"]),
                shift_tensor_left(row["temperatures"], pad_value=1),
            )
            ref_scores.append(pred)
            value = policy_loss(row, pred["logprobs"], scales)
            physical_losses.append(value.detach())
            value.backward()
        for k in ("logprobs", "entropy"):
            actual = preserve_record_shift(shift_tensor_right, out[k], plan, pad_value=-2.25)
            baseline = torch.cat([shift_tensor_right(s[k], pad_value=-2.25) for s in ref_scores], 1)
            torch.testing.assert_close(actual, baseline, atol=4e-5, rtol=3e-5)
        losses = policy_loss(step, out["logprobs"], scales, separate=True)
        torch.testing.assert_close(torch.stack(losses), torch.stack(physical_losses))
        sum(losses).backward()
        compared = 0
        for p, r in zip(model.parameters(), ref.parameters(), strict=True):
            if r.grad is None:
                assert p.grad is None
                continue
            dist.all_reduce(r.grad)
            r.grad /= 2
            torch.testing.assert_close(p.grad.full_tensor(), r.grad, atol=3e-5, rtol=7e-4)
            compared += 1
        assert compared >= 27
        opt.step()
        old_opt.step()
        for p, r in zip(model.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p.full_tensor(), r, atol=4e-6, rtol=6e-4)
            for field in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    opt.state[p][field].full_tensor(), old_opt.state[r][field], atol=4e-6, rtol=7e-4
                )
        # One rank loses eligibility. Both ranks fall back to the two complete physical records.
        if rank == 1:
            rows[0] = {**rows[0], "loss_mask": torch.zeros_like(rows[0]["loss_mask"])}
        fallback = fuse_rank_records(rows, budget, device="cpu")
        assert len(fallback) == 2 and all(isinstance(r, dict) for r in fallback)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("training", [True, False], ids=["train-mode", "pretrained-eval-mode"])
def test_wide_binary_filesystem_update_matches_two_independent_records(tmp_path, monkeypatch, training):
    from tests.unit.train.rl.test_packer import create_run_with_config

    monkeypatch.delenv("PRIME_ELASTIC_CONTEXT", raising=False)
    create_run_with_config(tmp_path, "run_default")
    torch.multiprocessing.spawn(_wide_binary_rank, args=(tmp_path, training), nprocs=2, join=True)


def test_four_judge_siblings_share_real_backbone_with_reinforce_ema(monkeypatch):
    from prime_rl.configs.trainer import EMAKLConfig, ReinforceLossConfig
    from prime_rl.trainer.batch import prepare_batch
    from prime_rl.trainer.packed_prefix import JudgePrefixBudget, judge_prefix_layout
    from prime_rl.trainer.rl.normalization import count_judge_tokens

    torch.set_num_threads(1)
    prefix = [1 + i % 13 for i in range(1033)]
    samples = [sample(prefix, i, i) for i in range(4)]
    for row in samples:
        row.judge_loss_weight = 0.3
    budget = JudgePrefixBudget(replace(TINY_GEOMETRY, fork_alignment=64), 16)
    packed = prepare_batch(samples, 4300, 1, [0] * 4, 1, sum, judge_budget=budget)[0]
    assert len(packed) == 1
    batch = object.__new__(DataLoader)._micro_batch_to_tensor(packed[0])
    lengths = batch["sequence_lengths"]
    layout = judge_prefix_layout(batch, budget, "cpu")
    assert layout is not None and layout.binary.shared == 1024 and len(layout.binary.suffixes) == 4
    tokens = batch["input_ids"]
    positions = batch["position_ids"]
    labels = shift_tensor_left(tokens)
    temperatures = shift_tensor_left(batch["temperatures"], pad_value=1)
    compact = tiny_policy(False, monkeypatch).eval()
    dense = deepcopy(compact)
    ema = deepcopy(compact)
    with torch.no_grad():
        ema.lm_head.weight.mul_(0.95)
        baseline = [
            predict(ema, *track)["logprobs"]
            for track in zip(
                *(field.split(lengths, 1) for field in (tokens, positions, labels, temperatures)), strict=True
            )
        ]
        ema_scores = shift_tensor_right(torch.cat(baseline, 1))
    loss_fn = setup_rl_loss_fn(ReinforceLossConfig(importance_cap=None, ema_kl=EMAKLConfig(coefficient=0.2)))

    def update(policy, layout):
        observed = []
        all_logits = []
        language = get_language_model(policy)

        def capture(_, args):
            observed.append(args[0].numel())

        def logits(_, args):
            with torch.no_grad():
                hidden = args[0]
                if layout is not None:
                    hidden = hidden.index_select(1, layout.occurrences)
                all_logits.append(torch.nn.functional.linear(hidden, policy.lm_head.weight))

        embedding_hook = language.embed_tokens.register_forward_pre_hook(capture)
        head_hook = policy.lm_head.register_forward_pre_hook(logits)
        parameters = {p.untyped_storage().data_ptr() for p in policy.parameters()}
        saved = {}

        def record(tensor):
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in parameters:
                saved[storage.data_ptr()] = storage.nbytes()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
            if layout is None:
                predictions = [
                    predict(policy, *track)
                    for track in zip(
                        *(field.split(lengths, 1) for field in (tokens, positions, labels, temperatures)), strict=True
                    )
                ]
            else:
                predictions = [predict(policy, tokens, positions, labels, temperatures, layout)]
            outputs = {k: torch.cat([pred[k] for pred in predictions], dim=1) for k in ("logprobs", "entropy")}
            fields = {
                k: split_token_stream(batch[k], lengths)
                for k in (
                    "inference_logprobs",
                    "advantages",
                    "loss_mask",
                    "rl_weights",
                )
            }
            loss = compute_loss(
                **fields,
                trainer_logprobs=split_token_stream(shift_tensor_right(outputs["logprobs"]), lengths),
                ref_logprobs=None,
                ce_weights=None,
                ref_kl_weights=None,
                ema_ref_logprobs=split_token_stream(ema_scores, lengths),
                judge_loss_weights=batch["judge_loss_weights"],
                judge_scale=count_judge_tokens([batch]),
                ce_scale=1,
                ref_kl_scale=1,
                rl_scale=1,
                rl_loss_fn=loss_fn,
            )[0]
        embedding_hook.remove()
        head_hook.remove()
        loss.backward()
        return outputs, torch.cat(all_logits, 1), loss, observed, sum(saved.values())

    ordinary, old_logits, old_loss, old_rows, old_bytes = update(dense, None)
    shared, logits, loss, rows, saved_bytes = update(compact, layout)
    assert old_rows == lengths and rows == [sum(lengths) - 3 * 1024]
    torch.testing.assert_close(logits, old_logits, atol=4e-5, rtol=3e-5)
    for k in ordinary:
        torch.testing.assert_close(shared[k], ordinary[k], atol=4e-5, rtol=3e-5)
    torch.testing.assert_close(loss, old_loss)
    compared = 0
    for p, reference in zip(compact.parameters(), dense.parameters(), strict=True):
        if reference.grad is not None:
            torch.testing.assert_close(p.grad, reference.grad, atol=3e-5, rtol=7e-4)
            compared += 1
    assert compared >= 27
    assert saved_bytes < old_bytes
    print(
        f"Backbone rows {sum(old_rows)} -> {sum(rows)}, retained nonparameter storage {old_bytes} -> {saved_bytes} bytes"
    )

    assert judge_prefix_layout({**batch, "judge_loss_weights": [0.3, None, 0.3, 0.3]}, budget, "cpu") is None
    changed = tokens.clone()
    changed[0, lengths[0] + 1032] += 1
    assert judge_prefix_layout({**batch, "input_ids": changed}, budget, "cpu") is None


def test_eight_long_judge_rollouts_share_within_original_record_cap():
    from prime_rl.trainer.batch import prepare_batch
    from prime_rl.trainer.packed_prefix import JudgePrefixBudget, judge_prefix_layout

    # Real dense 4B DeltaNet geometry. Eight 28k-token records exceed the 196608-token native debate cap.
    budget = JudgePrefixBudget(PrefixModelGeometry(4, 4 * 32 * 128 * 128 * 24, fork_alignment=64), 2560)
    assert budget.max_leaves == 4
    prefix = [1] * 20_000
    samples = []
    for i in range(8):
        row = sample(prefix, i, i)
        suffix = 8000
        row.token_ids = prefix + [i + 2] * suffix
        row.mask = [False] * len(prefix) + [True] * suffix
        row.advantages = [1.0] * 28_000
        row.temperatures = [1.0] * 28_000
        row.logprobs = [-3.0] * 28_000
        row.rl_weights = None
        row.judge_loss_weight = 0.3
        samples.append(row)
    records = prepare_batch(samples, 196608, 1, [0] * 8, 1, sum, judge_budget=budget)[0]
    assert [len(r.input_ids) for r in records] == [112_000, 112_000]
    layouts = [
        judge_prefix_layout(object.__new__(DataLoader)._micro_batch_to_tensor(r), budget, "cpu") for r in records
    ]
    assert all(layout is not None for layout in layouts)
    # Fork at a complete 64-token recurrent chunk. Each row retains 32 unaligned prompt tokens per sibling.
    assert sum(layout.representatives.numel() for layout in layouts) == 224_000 - 6 * 19_968


@pytest.mark.parametrize("workers,actor_length", [(1, 0), (1, 32_000), (2, 32_000)])
def test_judge_groups_preserve_dense_schedule_with_other_parents_and_actors(workers, actor_length):
    from prime_rl.trainer.batch import prepare_batch
    from prime_rl.trainer.packed_prefix import JudgePrefixBudget, judge_prefix_layout

    budget = JudgePrefixBudget(PrefixModelGeometry(4, 4 * 32 * 128 * 128 * 24, fork_alignment=64), 2560)
    rows = []
    for parent in range(2):
        for slot in range(8):
            rows.append(
                TrainingSample(
                    token_ids=[1 + parent] * 20_000 + [3 + slot] * 8000,
                    mask=[False] * 20_000 + [True] * 8000,
                    logprobs=[-1.0] * 28_000,
                    temperatures=[1.0] * 28_000,
                    advantages=[1.0] * 28_000,
                    judge_loss_weight=0.25,
                    env_name="judge",
                )
            )
    if actor_length:
        rows.append(
            TrainingSample(
                token_ids=[21] * actor_length,
                mask=[False] + [True] * (actor_length - 1),
                logprobs=[-1.0] * actor_length,
                temperatures=[1.0] * actor_length,
                advantages=[-1.0] * actor_length,
                env_name="actor",
            )
        )
    args = (rows, 196608, workers, [0] * len(rows), 1, sum)
    dense = prepare_batch(*args)
    grouped = prepare_batch(*args, judge_budget=budget)
    assert [len(rank) for rank in grouped] == [len(rank) for rank in dense]
    assert sum(len(b.input_ids) for rank in grouped for b in rank) == sum(len(s.token_ids) for s in rows)
    layouts = [
        judge_prefix_layout(object.__new__(DataLoader)._micro_batch_to_tensor(b), budget, "cpu")
        for rank in grouped
        for b in rank
    ]
    assert any(x is not None and len(x.binary.suffixes) == 4 for x in layouts)


def _judge_and_dense_rank(rank, path):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from prime_rl.trainer.batch import prepare_batch
    from prime_rl.trainer.packed_prefix import JudgePrefixBudget, judge_prefix_layout

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(path / "judge-rendezvous").as_uri(), rank=rank, world_size=2)
    try:
        model = tiny_policy(False, pytest.MonkeyPatch()).eval()
        reference = deepcopy(model)
        mesh = init_device_mesh("cpu", (2,))
        for layer in get_language_model(model).layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        prefix = [1 + i % 13 for i in range(1033)]
        tracks = [sample(prefix, i, i) for i in range(4 if rank == 0 else 1)]
        if rank == 0:
            for track in tracks:
                track.judge_loss_weight = 0.25
        budget = JudgePrefixBudget(replace(TINY_GEOMETRY, fork_alignment=64), 16)
        (row,) = prepare_batch(tracks, 4300, 1, [0] * len(tracks), 1, sum, judge_budget=budget)[0]
        batch = object.__new__(DataLoader)._micro_batch_to_tensor(row)
        layout = judge_prefix_layout(batch, budget, "cpu")
        assert (layout is not None) == (rank == 0)
        x = batch["input_ids"]
        fields = [x, batch["position_ids"], shift_tensor_left(x), shift_tensor_left(batch["temperatures"], pad_value=1)]
        packed = predict(model, *fields, layout=layout)["logprobs"]
        scores = [
            predict(reference, *track)["logprobs"]
            for track in zip(*(t.split(batch["sequence_lengths"], 1) for t in fields), strict=True)
        ]
        # Independent signed gradients for the same prediction rows on both sides.
        coefficients = shift_tensor_left(batch["loss_mask"] * batch["advantages"]) / 16
        (packed * coefficients).sum().backward()
        (torch.cat(scores, dim=1) * coefficients).sum().backward()
        compared = 0
        for p, r in zip(model.parameters(), reference.parameters(), strict=True):
            if r.grad is not None:
                dist.all_reduce(r.grad)
                torch.testing.assert_close(p.grad.full_tensor(), r.grad / 2, atol=3e-5, rtol=7e-4)
                compared += 1
        assert compared >= 27
    finally:
        dist.destroy_process_group()


def test_forked_judge_rank_and_ordinary_actor_rank_share_fsdp_collectives(tmp_path):
    torch.multiprocessing.spawn(_judge_and_dense_rank, args=(tmp_path,), nprocs=2, join=True)


def test_measured_short_panel_can_trade_one_call_for_fewer_projection_tiles():
    from prime_rl.trainer.batch import prepare_batch
    from prime_rl.trainer.packed_prefix import JudgePrefixBudget, judge_prefix_layout

    budget = JudgePrefixBudget(PrefixModelGeometry(4, 4 * 32 * 128 * 128 * 24, 64), 2560, allow_extra_row=True)
    rows = []
    for slot in range(8):
        n = 2048 + 240 + slot
        rows.append(
            TrainingSample(
                token_ids=[1] * 2048 + [slot + 2] * (n - 2048),
                mask=[False] * 2048 + [True] * (n - 2048),
                logprobs=[-2.0] * n,
                temperatures=[1.0] * n,
                advantages=[1.0] * n,
                judge_loss_weight=0.25,
                env_name="judge",
            )
        )
    args = (rows, 196608, 1, [0] * len(rows), 1, sum)
    assert len(prepare_batch(*args)[0]) == 1
    assert len(prepare_batch(*args, judge_budget=replace(budget, allow_extra_row=False))[0]) == 1
    records = prepare_batch(*args, judge_budget=budget)[0]
    assert len(records) == 2
    layouts = [
        judge_prefix_layout(object.__new__(DataLoader)._micro_batch_to_tensor(r), budget, "cpu") for r in records
    ]
    assert sum(l.representatives.numel() for l in layouts) == 6044
