"""Cooperative filesystem weight publication: real multi-rank CPU Gloo runs and real converters."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from transformers.core_model_loading import revert_weight_conversion

from prime_rl.trainer.models.qwen3.modeling_qwen3 import Qwen3PreTrainedModel
from prime_rl.trainer.models.qwen3_5_moe import modeling_qwen3_5_moe
from prime_rl.trainer.models.qwen3_moe.converting_qwen3_moe import convert_tt_layer_to_hf, convert_tt_to_hf_moe
from prime_rl.trainer.rl.broadcast import cooperative
from prime_rl.utils.elastic_execution import storage

WORKER = Path(__file__).with_name("cooperative_broadcast_worker.py")
_spec = importlib.util.spec_from_file_location(WORKER.stem, WORKER)
worker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(worker)

gloo = pytest.mark.skipif(not dist.is_gloo_available(), reason="needs the Gloo backend")
INDEX = "model.safetensors.index.json"
WORLD_SIZE = 4  # Three ownership units, so the last rank owns nothing.


def run_ranks(tmp_path, port, scenario, world_size=WORLD_SIZE):
    (tmp_path / "run").mkdir()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)}
    command = [sys.executable, str(WORKER)]
    ranks = [
        subprocess.Popen([*command, str(rank), str(world_size), str(port), str(tmp_path), scenario], env=env)
        for rank in range(world_size)
    ]
    try:
        codes = [process.wait(timeout=240) for process in ranks]
    finally:
        for process in ranks:
            if process.poll() is None:
                process.kill()
    if set(codes) == {worker.UNSUPPORTED}:
        pytest.skip("DTensor collectives are unavailable on CPU Gloo here")
    assert codes == [0] * world_size
    return [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(world_size)]


def load_export(export, stable=True):
    index = json.loads((export / INDEX).read_text())
    shards = sorted(path.name for path in export.glob("*.safetensors"))
    assert shards == [f"model-{i:05d}-of-{len(shards):05d}.safetensors" for i in range(1, len(shards) + 1)]
    assert sorted(path.name for path in export.iterdir()) == sorted([*shards, INDEX, *(["STABLE"] if stable else [])])
    tensors = {}
    for shard in shards:
        loaded = load_file(export / shard)
        assert all(index["weight_map"][name] == shard for name in loaded)
        tensors.update(loaded)
    assert index["weight_map"].keys() == tensors.keys()
    assert index["metadata"]["total_size"] == sum(tensor.nbytes for tensor in tensors.values())
    return index, shards, tensors


def expected_weights(scenario="fixed", shift=0.0, bf16=()):
    """The real Transformers reverse conversion of the full state dict: the master-only reference."""
    model = worker.build_model(scenario)
    state = {key: value.clone() for key, value in model.state_dict().items()}
    state["embed.weight"] += shift
    for key in bf16:
        state[key] = state[key].to(torch.bfloat16)
    return revert_weight_conversion(model, state)


def assert_weights(tensors, expected):
    assert tensors.keys() == expected.keys()
    for name, value in expected.items():
        assert tensors[name].dtype == value.dtype and torch.equal(tensors[name], value), name


@gloo
def test_ranks_write_owned_layers_and_rank_zero_installs_then_advertises(tmp_path, free_port):
    events = run_ranks(tmp_path, free_port, "fixed")
    broadcasts = tmp_path / "run/broadcasts"
    assert all(rank["raised"][:3] == [None, None, None] for rank in events)
    assert sorted(path.name for path in broadcasts.iterdir()) == ["step_1", "step_2", "step_3", "step_4"]

    # The declared renaming really renames, and each rank's slice converts as the full state dict does.
    model = worker.build_model()
    state = model.state_dict()
    expected = expected_weights()
    assert len(expected) == len(state) and expected.keys() != state.keys()

    # The republished step 1 kept its original bytes; step 2 carries the later weights.
    index, shards, tensors = load_export(broadcasts / "step_1")
    assert_weights(tensors, expected)
    assert (broadcasts / "step_1/STABLE").read_bytes() == b""
    assert_weights(load_export(broadcasts / "step_2")[2], expected_weights(shift=1.0))

    # Whole layers have one owner, every owner writes its own shards, and an empty rank writes none.
    written = [set(rank["written"]) for rank in events]
    assert written[3] == set() and all(written[:3])
    assert sorted(name for rank in written for name in rank) == shards
    layer = revert_weight_conversion(model, {key: value for key, value in state.items() if "layers.0." in key})
    assert {name for name, shard in index["weight_map"].items() if shard in written[1]} == set(layer)

    # Shards, then the index, then the atomic install, then the marker. Only rank zero commits.
    complete = sorted([*shards, INDEX])
    assert [install["staged"] for install in events[0]["installs"]] == [shards, shards]
    assert [install["installed"] for install in events[0]["installs"]] == [complete, complete]
    assert not any(install["target_existed"] for install in events[0]["installs"])
    assert events[0]["markers"] == [complete, complete]
    assert all(not rank["installs"] and not rank["markers"] for rank in events[1:])

    # Another attempt's unadvertised directory is refused before any rank gathers or writes. Fixed
    # mode raises on every rank, and the directory keeps exactly its own files. The advertised step 1
    # was not gathered or rewritten either.
    assert [path.name for path in (broadcasts / "step_3").iterdir()] == ["foreign"]
    # Nothing could ever advertise that version, so the only run's refusal is raised on every rank.
    assert all("exists without STABLE" in rank["raised"][3] for rank in events)
    for rank in events:
        assert rank["gathers"] == [0, 2]
        assert rank["writes"][0] == rank["writes"][1] and rank["writes"][2] == rank["writes"][3]

    # STABLE with no checkpoint is not a publication: every rank raises the same actionable error
    # before any gather or write, and the marker directory keeps exactly its own file.
    assert all(len(rank["raised"]) == 5 for rank in events)
    assert all("marked STABLE but holds no safetensors checkpoint" in rank["raised"][4] for rank in events)
    assert [path.name for path in (broadcasts / "step_4").iterdir()] == ["STABLE"]


@gloo
def test_distributed_weights_keep_bf16(tmp_path, free_port):
    run_ranks(tmp_path, free_port, "dtensor")
    expected = expected_weights(bf16=["layers.1.weight"])
    assert_weights(load_export(tmp_path / "run/broadcasts/step_1")[2], expected)


@gloo
def test_declared_many_key_converter_keeps_the_master_only_export(tmp_path, free_port):
    events = run_ranks(tmp_path, free_port, "fallback")
    assert all(rank["raised"] == [None] and not rank["written"] and not rank["installs"] for rank in events)
    export = tmp_path / "run/broadcasts/step_1"
    assert sorted(path.name for path in export.iterdir()) == ["STABLE", "model.safetensors"]
    expected = expected_weights("fallback")
    assert len(expected) == len(worker.build_model().state_dict()) - 1  # Two layers' weights became one tensor.
    assert_weights(load_file(export / "model.safetensors"), expected)


@gloo
def test_elastic_failures_fail_closed_and_an_equal_retry_reattests(tmp_path, free_port, monkeypatch):
    events = run_ranks(tmp_path, free_port, "elastic")
    for rank in events:
        assert "injected shard write failure" in rank["raised"][0]
        assert "injected certifier crash" in rank["raised"][1]
        assert "exists without STABLE" in rank["raised"][2]
        assert rank["raised"][3:] == [None, None]
        # The refused and the re-attested publication gather and write nothing on any rank.
        assert rank["gathers"] == [0, 1, 3]
        assert rank["writes"][1] == rank["writes"][2] and rank["writes"][3] == rank["writes"][4]
        assert rank["readbacks"] == []  # Receipts come from source bytes, not shard rereads.

    # A failed write installs nothing and leaves no staging directory. A crash after the install
    # leaves an unadvertised directory, which the retry neither moves, deletes, adopts nor rewrites.
    assert events[0]["broadcasts"] == [[], ["step_1"], ["step_1"], ["step_1", "step_2"], ["step_1", "step_2"]]
    assert [install["target_existed"] for install in events[0]["installs"]] == [False, False]
    broadcasts = tmp_path / "run/broadcasts"
    assert_weights(load_export(broadcasts / "step_1", stable=False)[2], expected_weights())
    export = broadcasts / "step_2"
    index, shards, tensors = load_export(export)
    assert_weights(tensors, expected_weights(shift=1.0))  # Not the weights trained after it was advertised.

    # Each rank hashes one source buffer at a time. The first shard a rank writes in a publication
    # always finds the worker idle, and every tensor here is a plain CPU tensor, so that shard must
    # carry a receipt, valid across the rename. A later shard has one only if the worker had
    # finished, so it is optional, and the certifier reads back whatever has none.
    files = sorted([*shards, INDEX])
    record = {"step": 2, "kind": "full", "base_model": "test"}
    # What each rank wrote for the successful step 2, in write order.
    owned = [rank["written"][rank["writes"][2] : rank["writes"][3]] for rank in events]
    assert sorted(name for names in owned for name in names) == shards
    assert all(owned[:3]) and owned[3] == []
    required = {names[0] for names in owned if names}
    assert len(required) < len(shards)  # Some owner writes several shards.
    first, retry = events[0]["published"]
    receipts = first.pop("receipts")
    assert first == {**record, "files": files}
    assert required <= set(receipts) <= set(shards)
    digests = {shard: storage.sha256_file(export / shard) for shard in shards}  # Independent full-file reads.
    assert receipts == {name: digests[name] for name in receipts}
    # The equal retry re-attests the same inventory without receipts.
    assert retry == {**record, "files": ["STABLE", *files], "receipts": {}}
    assert not any(rank["published"] for rank in events[1:])

    # The certifier reads back exactly the shards it holds no receipt for: with the receipts the
    # run produced, then with the guaranteed ones alone, which always leave shards to read.
    identity = {"run_uid": "run", "attempt_uid": "attempt", "term": 1, "generation": 0}
    identity.update(record)
    read = storage._digest
    hashed = []

    def recording_read(path):
        hashed.append(os.path.basename(str(path)))
        return read(path)

    monkeypatch.setattr(storage, "_digest", recording_read)
    for supplied in (set(receipts), required):
        written = {name: storage.WrittenShard(os.stat(export / name), receipts[name]) for name in supplied}
        hashed.clear()
        manifest = storage.weight_manifest(export, files, identity=identity, written_shards=written)
        assert {name for name in hashed if name in shards} == set(shards) - supplied
        storage.verify_weight_manifest(export, manifest)


@gloo
def test_fixed_single_run_failures_raise_on_every_rank(tmp_path, free_port):
    events = run_ranks(tmp_path, free_port, "fixed_failures", world_size=2)
    broadcasts = tmp_path / "run/broadcasts"
    assert events[0]["raised"] == events[1]["raised"]  # One decision, raised by both ranks.
    converted, written, installed, published, republished, refused = events[0]["raised"]

    # Rank 1's conversion failure reaches both ranks before any shard is written, as the old gather's did.
    assert "before any shard was written" in converted
    assert "rank 1: OSError: injected conversion failure" in converted
    assert all(rank["writes"][0] == 0 for rank in events)

    # A write that fails on rank 1 and an install that fails on rank zero alone both raise on both ranks.
    assert "run 0:" in written and "rank 1: OSError: injected shard write failure" in written
    assert "run 0:" in installed and "injected install failure" in installed

    # No failure left a step or staging directory behind, so the same version then published, once.
    assert (published, republished) == (None, None)
    assert events[0]["broadcasts"] == [[], [], [], ["step_1"], ["step_1"], ["step_1", "step_2"]]
    assert [install["target_existed"] for install in events[0]["installs"]] == [False]
    assert len(events[0]["markers"]) == 1 and not events[1]["installs"] and not events[1]["markers"]
    assert_weights(load_export(broadcasts / "step_1")[2], expected_weights())  # Not the later weights.

    # The advertised republication and the refused target gather nothing; the refusal is raised, and
    # the other attempt's directory keeps exactly its own file.
    assert all(rank["gathers"] == [0, 1, 2, 3] for rank in events)
    assert "run 0:" in refused and "exists without STABLE" in refused
    assert [path.name for path in (broadcasts / "step_2").iterdir()] == ["foreign"]


@gloo
def test_fixed_live_failure_beside_a_published_sibling_is_logged_and_all_live_failures_raise(tmp_path, free_port):
    events = run_ranks(tmp_path, free_port, "fixed_siblings", world_size=2)
    assert events[0]["raised"] == events[1]["raised"]
    skipped, tolerated, refused, converted = events[0]["raised"]

    # A removed run is skipped without an error and is not recreated; its sibling is published.
    assert skipped is None
    assert not (tmp_path / "gone").exists()
    broadcasts = tmp_path / "run/broadcasts"
    assert_weights(load_export(broadcasts / "step_1")[2], expected_weights())

    # One live run that cannot be published, beside a published live sibling, is logged and training
    # goes on. The blocked target keeps exactly its own file.
    assert tolerated is None
    assert_weights(load_export(broadcasts / "step_2")[2], expected_weights(shift=1.0))
    blocked = tmp_path / "blocked/broadcasts"
    assert sorted(path.name for path in blocked.iterdir()) == ["step_2", "step_3"]
    assert [path.name for path in (blocked / "step_2").iterdir()] == ["foreign"]

    # When every live run fails, the removed run is no healthy sibling: both ranks raise, naming each
    # live run and not the removed one, and both foreign targets keep exactly their own file.
    assert "run 0:" in refused and "run 2:" in refused and "run 1:" not in refused
    assert refused.count("exists without STABLE") == 2
    for target in (broadcasts / "step_3", blocked / "step_3"):
        assert [path.name for path in target.iterdir()] == ["foreign"]

    # A failure before any write raises with several runs too, and leaves no new step or staging directory.
    assert "before any shard was written" in converted and "injected conversion failure" in converted
    assert sorted(path.name for path in broadcasts.iterdir()) == ["step_1", "step_2", "step_3"]


class StackedExperts:
    """Format checks as the Qwen3.5 MoE class declares them, over the real Qwen3 MoE layer converter."""

    @staticmethod
    def is_prime_state_dict(state):
        return any("mlp.experts.w1" in name for name in state)

    @staticmethod
    def is_hf_state_dict(state):
        return any("mlp.experts.1.up_proj" in name for name in state)

    @staticmethod
    def convert_layer_to_hf(state, layer_idx):
        convert_tt_layer_to_hf(state, layer_idx)
        return state


def moe_state():
    torch.manual_seed(0)
    state = {"model.embed_tokens.weight": torch.randn(4, 2), "model.norm.weight": torch.randn(2)}
    for layer in range(3):
        prefix = f"model.layers.{layer}."
        state[prefix + "self_attn.q_proj.weight"] = torch.randn(2, 2)
        state[prefix + "mlp.router.gate.weight"] = torch.randn(3, 2)
        state[prefix + "mlp.experts.w1"] = torch.randn(3, 4, 2)
        state[prefix + "mlp.experts.w2"] = torch.randn(3, 2, 4)
        state[prefix + "mlp.experts.w3"] = torch.randn(3, 4, 2)
    return state


def test_per_layer_prime_conversion_equals_the_full_converter():
    expected = moe_state()
    convert_tt_to_hf_moe(expected)
    # Two ranks' slices: non-contiguous complete layers, and the non-layer weights with one layer.
    slices = [{}, {}]
    for name, value in moe_state().items():
        slices["layers.0." in name or "layers.2." in name][name] = value
    converted = {}
    for owned in slices:
        converted.update(cooperative.convert_owned_weights(StackedExperts(), owned, prime=True))
    assert_weights(converted, expected)


def test_layer_left_in_prime_format_fails_closed():
    class Skips(StackedExperts):
        convert_layer_to_hf = staticmethod(lambda state, layer_idx: state)

    with pytest.raises(ValueError, match="left in prime format"):
        cooperative.convert_owned_weights(Skips(), moe_state(), prime=True)


def test_only_reviewed_prime_conversions_are_layer_local():
    class Overrides(Qwen3PreTrainedModel):
        @classmethod
        def convert_to_hf(cls, state_dict):
            return state_dict

    assert cooperative._prime_conversion_is_layer_local(Qwen3PreTrainedModel)
    assert cooperative._prime_conversion_is_layer_local(modeling_qwen3_5_moe.Qwen3_5MoePreTrainedModel)
    assert cooperative._prime_conversion_is_layer_local(modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM)
    assert not cooperative._prime_conversion_is_layer_local(Overrides)
    assert not cooperative._prime_conversion_is_layer_local(StackedExperts)


@gloo
@pytest.mark.parametrize("scenario, bf16", [("tied", ()), ("tied_dtensor", ("embed.weight", "head.weight"))])
def test_tied_weights_are_both_written_by_one_owner(tmp_path, free_port, scenario, bf16):
    # Plain CPU tensors share storage; two DTensor gathers do not. Both export the same two names.
    events = run_ranks(tmp_path, free_port, scenario)
    assert all(rank["raised"] == [None] for rank in events)
    index, _, tensors = load_export(tmp_path / "run/broadcasts/step_1")
    assert_weights(tensors, expected_weights(scenario, bf16=bf16))
    assert torch.equal(tensors["embed.weight"], tensors["head.weight"])
    files = {index["weight_map"][name] for name in ("embed.weight", "head.weight")}
    owners = [rank for rank, record in enumerate(events) if files & set(record["written"])]
    assert len(owners) == 1 and files <= set(events[owners[0]]["written"])


def vlm_state():
    state = {"model.language_model." + name.removeprefix("model."): value for name, value in moe_state().items()}
    state["model.visual.blocks.0.attn.proj.weight"] = torch.randn(2, 2)
    state["lm_head.weight"] = torch.randn(4, 2)
    return state


def test_real_qwen3_5_vlm_wrappers_convert_layers_as_the_full_converter(monkeypatch):
    # The class methods and key remaps are the real ones. The expert converter beneath them is
    # pinned to the Qwen3 MoE one, whose layout this fixture is written for.
    monkeypatch.setattr(modeling_qwen3_5_moe, "convert_tt_to_hf_moe", convert_tt_to_hf_moe)
    monkeypatch.setattr(modeling_qwen3_5_moe, "convert_tt_layer_to_hf", convert_tt_layer_to_hf)
    model = modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM
    expected = model.convert_to_hf(vlm_state())
    assert not model.is_prime_state_dict(expected)
    assert any(name.startswith("model.language_model.layers.") for name in expected)
    slices = [{}, {}]
    for name, value in vlm_state().items():
        slices["layers.0." in name or "layers.2." in name][name] = value
    converted = {}
    for owned in slices:
        converted.update(cooperative.convert_owned_weights(model, owned, prime=True))
    assert_weights(converted, expected)


def test_only_prime_layers_reach_the_layer_converter():
    calls = []

    class Records(StackedExperts):
        @staticmethod
        def convert_layer_to_hf(state, layer_idx):
            calls.append((layer_idx, sorted(state)))
            return StackedExperts.convert_layer_to_hf(state, layer_idx)

    vision = "model.visual.layers.1.proj.weight"  # A "layers.N" name that is not a decoder layer.
    state = moe_state()
    state[vision] = torch.randn(2, 2)
    expected = moe_state()
    convert_tt_to_hf_moe(expected)
    expected[vision] = state[vision]
    assert_weights(cooperative.convert_owned_weights(Records(), state, prime=True), expected)
    assert [layer for layer, _ in calls] == [0, 1, 2]
    assert not any("visual" in name for _, names in calls for name in names)


def test_vlm_remap_guard_trips_only_on_weights_the_layer_wrapper_never_sees():
    names = list(vlm_state())
    assert not cooperative.vlm_remap_moves_other_weights(names)
    assert not cooperative.vlm_remap_moves_other_weights(moe_state())
    assert cooperative.vlm_remap_moves_other_weights([*names, "model.projector.weight"])


def receipt_state():
    torch.manual_seed(0)
    return {
        "a": torch.randn(64, 3),
        "b": torch.arange(10, dtype=torch.int64),
        "c": torch.randn(5).to(torch.bfloat16),
        "d": torch.empty(0, 4),
    }


def test_owned_receipts_hash_source_bytes_without_rereading_payload(tmp_path, monkeypatch):
    readback = storage._digest

    def no_readback(path):
        raise AssertionError(f"trainer reread {path}")

    monkeypatch.setattr(storage, "_digest", no_readback)
    written = cooperative.write_owned_shards(receipt_state(), [["a", "c", "d"], ["b"]], tmp_path, 1, 2, receipts=True)
    monkeypatch.setattr(storage, "_digest", readback)
    assert written[cooperative.shard_filename(1, 2)].receipt is not None  # The first shard finds the worker idle.
    for filename, report in written.items():
        info = os.stat(tmp_path / filename)
        assert report.size == info.st_size
        if report.receipt is not None:  # A busy worker leaves the second one to the certifier.
            sha256 = storage.sha256_file(tmp_path / filename)  # Independent full-file verifier.
            assert report.receipt == (info.st_ino, info.st_mtime_ns, info.st_ctime_ns, sha256)


def test_plain_owned_writes_start_no_worker(tmp_path, monkeypatch):
    def no_pool(*args, **kwargs):
        raise AssertionError("worker pool on the no-hash path")

    monkeypatch.setattr(cooperative, "ThreadPoolExecutor", no_pool)
    written = cooperative.write_owned_shards(receipt_state(), [["a", "c"], ["b", "d"]], tmp_path, 1, 2)
    assert all(report.receipt is None for report in written.values())


def test_unsupported_sources_fall_back_to_certifier_readback(tmp_path, monkeypatch):
    from prime_rl.trainer.rl.broadcast import shards

    monkeypatch.setattr(shards, "source_digestible", lambda tensors: False)
    written = cooperative.write_owned_shards(receipt_state(), [["a", "b", "c"]], tmp_path, 1, 1, receipts=True)
    assert [report.receipt for report in written.values()] == [None]


def test_a_shard_that_differs_from_its_source_fails_instead_of_losing_its_receipt(tmp_path, monkeypatch):
    save = cooperative.save_file

    def padded(tensors, path, metadata=None):
        save(tensors, path, metadata=metadata)
        with open(path, "ab") as stream:
            stream.write(b"\0")

    monkeypatch.setattr(cooperative, "save_file", padded)
    with pytest.raises(ValueError, match="length differs from its source"):
        cooperative.write_owned_shards(receipt_state(), [["a", "b"]], tmp_path, 1, 1, receipts=True)


@gloo
def test_fresh_elastic_branch_publishes_into_an_uncreated_run_directory(tmp_path, free_port):
    # Native generation's scratch output directory holds rollouts/ and no run directory yet.
    output = tmp_path / "output"
    (output / "rollouts").mkdir(parents=True)
    (output / "rollouts" / "rollout.jsonl").write_text("rollout")
    events = run_ranks(tmp_path, free_port, "elastic_fresh", world_size=2)
    for rank in events:
        assert rank["fresh"]  # run_default did not exist before the first publication into it.
        missing, interrupted, retried = rank["raised"]
        assert "Missing export path for run 0" in missing
        assert "injected shard write failure" in interrupted
        assert retried is None
        assert rank["gathers"] == [1, 2] and rank["writes"][0] == 0  # Failing closed gathers and writes nothing.

    # Only the run directory and its broadcasts directory were created: nothing above the run, nothing
    # beside it, and the failed attempt left no staging directory for its retry to trip over.
    assert not (tmp_path / "absent").exists()
    assert sorted(path.name for path in output.iterdir()) == ["rollouts", "run_default"]
    assert [path.name for path in (output / "rollouts").iterdir()] == ["rollout.jsonl"]
    assert [path.name for path in (output / "run_default").iterdir()] == ["broadcasts"]
    assert events[0]["broadcasts"] == [[], [], ["step_1"]]

    # The retry installed one complete snapshot and advertised it once. Its weights, ownership and
    # receipts are the cooperative path's, checked by the fixed and elastic tests.
    load_export(output / "run_default/broadcasts/step_1")
    assert [record["step"] for record in events[0]["published"]] == [1]
    assert not events[1]["published"]
