import json
from dataclasses import replace

import pytest
import torch

from prime_rl.configs.trainer import BinaryPrefixConfig, TrainerConfig
from prime_rl.trainer.binary_batch import BinaryPrefixBudget, BinaryStep, fuse_rank_records, preserve_record_shift
from prime_rl.trainer.rl.loss import shift_tensor_left


def two_records():
    rows = []
    for token in (2, 3):
        ids = torch.tensor([[1] * 520 + [token] * 12])
        m = ids == token
        rows.append(
            dict(
                input_ids=ids,
                position_ids=torch.arange(ids.numel())[None],
                loss_mask=m,
                sequence_lengths=[ids.numel()],
                run_id="policy",
                run_step=7,
            )
        )
    return rows


def test_binary_candidate_streams_preserve_record_boundaries():
    rows = two_records()
    for index, row in enumerate(rows):
        ids = row["input_ids"]
        head = torch.stack((ids, ids + index + 1), dim=-1)
        row.update(
            sampler_topk_ids=head,
            sampler_topk_logprobs=-head.float(),
            advantages=ids.float(),
            inference_logprobs=-ids.float(),
            temperatures=torch.ones_like(ids),
            token_policy_versions=None,
            rl_weights=None,
            env_names=["test"],
            lora_num_tokens=torch.tensor([ids.numel()]),
        )
    budget = BinaryPrefixBudget(570, 1100, 64, 4, 1024**2)
    (step,) = fuse_rank_records(rows, budget, device="cpu")
    joined = step.materialize()
    for name in ("sampler_topk_ids", "sampler_topk_logprobs"):
        torch.testing.assert_close(joined[name], torch.cat([row[name] for row in rows], dim=1))
        torch.testing.assert_close(
            preserve_record_shift(shift_tensor_left, joined[name], step.plan),
            torch.cat([shift_tensor_left(row[name]) for row in rows], dim=1),
        )
    rows[0].pop("sampler_topk_ids")
    assert fuse_rank_records(rows, budget, device="cpu") == rows


@pytest.mark.parametrize(
    "reason",
    [
        "empty",
        "identical",
        "mask",
        "weights",
        "run",
        "step",
        "position",
        "boundary",
        "media",
        "logical",
        "physical",
        "conv",
        "workspace",
    ],
)
def test_binary_fallback_keeps_two_original_records(reason):
    rows = two_records()
    a, b = rows
    budget = BinaryPrefixBudget(570, 1100, 64, 4, 1024**2)
    assert isinstance(fuse_rank_records(rows, budget, device="cpu")[0], BinaryStep)
    if reason == "empty":
        b.update(input_ids=b["input_ids"][:, :0], loss_mask=b["loss_mask"][:, :0], sequence_lengths=[0])
    elif reason == "identical":
        b["input_ids"] = a["input_ids"]
    elif reason == "mask":
        b["loss_mask"].zero_()
    elif reason == "weights":
        b["rl_weights"] = torch.zeros_like(b["input_ids"])
    elif reason == "run":
        b["run_id"] = "other"
    elif reason == "step":
        b["run_step"] = 8
    elif reason == "position":
        b["position_ids"][0, 4] = 1
    elif reason == "boundary":
        b["loss_mask"][0, 0] = True
    elif reason == "media":
        b["mm_kwargs"] = {"image": 1}
    elif reason == "logical":
        budget = replace(budget, logical=1063)
    elif reason == "physical":
        budget = replace(budget, physical=531)
    elif reason == "conv":
        budget = replace(budget, physical=552)
    elif reason == "workspace":
        budget = replace(budget, head_workspace_bytes=4096)
    out = fuse_rank_records(rows, budget, device="cpu")
    assert len(out) == 2 and out[0] is a and out[1] is b


def test_inactive_prefix_config_retains_historical_resolved_checkpoint(tmp_path):
    from internal.elastic_run.fixed_import import _typed_source
    from internal.elastic_run.planner import semantic_fingerprint
    from internal.elastic_run.profile import EXECUTION_LEAVES

    assert "share_prefixes" not in TrainerConfig().data.model_json_schema()["properties"]
    historical = TrainerConfig().model_dump(mode="json")
    historical["data"].pop("binary_prefix", None)
    path = tmp_path / "trainer.json"
    path.write_text(json.dumps(historical))
    typed, _ = _typed_source(TrainerConfig, path)

    def fingerprint(config):
        return semantic_fingerprint({"trainer": config}, EXECUTION_LEAVES)

    baseline = fingerprint(historical)
    assert fingerprint(typed.model_dump(mode="json")) == baseline
    typed.data.binary_prefix = "off"
    ordinary = fingerprint(typed.model_dump(mode="json"))
    typed.data.binary_prefix = BinaryPrefixConfig(max_logical_tokens=172032)
    assert len({baseline, ordinary, fingerprint(typed.model_dump(mode="json"))}) == 3


def test_recurrent_chunk_alignment_preserves_logical_rows_and_bounds():
    from prime_rl.trainer.packed_prefix import _binary_layout

    rows = two_records()
    dense = torch.cat([row["input_ids"] for row in rows], dim=1)
    budget = BinaryPrefixBudget(570, 1100, 64, 4, 1024**2, fork_alignment=64)
    [step] = fuse_rank_records(rows, budget, device="cpu")
    assert (step.plan.shared, step.plan.first, step.plan.second) == (512, 20, 20)
    layout = _binary_layout(step.plan, budget.conv_width, "cpu")
    compact = dense.index_select(1, layout.representatives)
    torch.testing.assert_close(compact.index_select(1, layout.occurrences), dense)
    assert torch.equal(compact[0, 512:520], compact[0, 532:540])
    assert budget.shared_tokens(6360, 18667, 6051) == 0  # This budget is too small.
    assert (
        replace(budget, physical=131072, logical=172032, head_workspace_bytes=3072 * 2**20).shared_tokens(
            6360, 18667, 6051
        )
        == 6016
    )
    assert all(
        a is b for a, b in zip(fuse_rank_records(rows, replace(budget, physical=556), device="cpu"), rows, strict=True)
    )
    assert budget.shared_tokens(532, 532, 532) == 0 and budget.shared_tokens(520, 532, 520) == 0
    assert budget.shared_tokens(532, 532, 511) == 0
    assert replace(budget, fork_alignment=1).shared_tokens(532, 532, 520) == 520


def test_unsupported_second_record_bypasses_both_target_scans():
    a, b = two_records()
    # Accessing the first mask would raise. The second record's CE stream rules out fusion.
    a["loss_mask"] = None
    b["ce_weights"] = torch.ones_like(b["input_ids"])
    budget = BinaryPrefixBudget(570, 1100, 64, 4, 1024**2)
    out = fuse_rank_records([a, b], budget, device="cpu")
    assert out[0] is a and out[1] is b


def test_late_memory_veto_keeps_every_original_record_and_skips_candidate_scan(monkeypatch):
    from prime_rl.trainer import binary_batch

    rows = two_records()
    budget = BinaryPrefixBudget(570, 1100, 64, 4, 1024**2)
    monkeypatch.setattr(binary_batch, "_candidate", lambda *a: pytest.fail("a vetoed rank should not scan records"))
    out = fuse_rank_records(rows, budget, device="cpu", local_fusion_allowed=False)
    assert len(out) == len(rows) and all(a is b for a, b in zip(out, rows, strict=True))


def test_binary_fork_state_for_real_model():
    from types import SimpleNamespace

    from prime_rl.trainer.packed_prefix import PrefixModelGeometry

    geometry = PrefixModelGeometry.from_text_config(
        SimpleNamespace(
            linear_num_value_heads=32,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8,
        )
    )
    assert geometry.state_bytes_across_layers == 48 * 1024**2
    assert geometry.fits_state_slots(3)
    over_budget = PrefixModelGeometry(4, 96 * 1024**2)
    assert not over_budget.fits_state_slots(3)

    assert PrefixModelGeometry.from_text_config(SimpleNamespace()) is None
