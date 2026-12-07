import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from prime_rl.trainer.weights import (
    ensure_converted_weights,
    load_state_dict,
    managed_conversion_cache_root,
    prepare_managed_conversion,
)


def _convert(state):
    state["converted.weight"] = state.pop("original.weight")


@pytest.mark.parametrize("partial", ["empty", "missing-key", "truncated"])
def test_incomplete_conversion_is_rebuilt_from_unchanged_source(tmp_path, partial):
    original = torch.arange(4, dtype=torch.float32)
    save_file({"original.weight": original}, tmp_path / "model.safetensors")
    source = (tmp_path / "model.safetensors").read_bytes()
    destination = tmp_path / "prime"
    destination.mkdir()
    if partial == "missing-key":
        save_file({"wrong.weight": original}, destination / "model.safetensors")
    elif partial == "truncated":
        (destination / "model.safetensors").write_bytes(b"truncated")
    assert ensure_converted_weights(tmp_path, "prime", _convert, {"converted.weight"}) == destination
    torch.testing.assert_close(load_state_dict(destination)["converted.weight"], original)
    assert (tmp_path / "model.safetensors").read_bytes() == source
    assert not list(tmp_path.glob(".prime-conversion-*/"))


@pytest.mark.parametrize("owned", [False, True])
def test_failed_conversion_does_not_publish_partial_weights(tmp_path, owned):
    source = tmp_path / "source"
    source.mkdir()
    save_file({"original.weight": torch.ones(2)}, source / "model.safetensors")
    root = tmp_path / "owned-cache" if owned else source
    root.mkdir(exist_ok=True)
    destination = root / "prime"
    destination.mkdir()
    (destination / "partial").write_text("previous interrupted attempt")

    def broken(state):
        state.clear()
        raise RuntimeError("conversion interrupted")

    with pytest.raises(RuntimeError, match="conversion interrupted"):
        ensure_converted_weights(source, "prime", broken, {"converted.weight"}, cache_root=root if owned else None)
    assert (destination / "partial").read_text() == "previous interrupted attempt"
    assert not list(root.glob(".prime-conversion-*/"))


@pytest.mark.parametrize("owned", [False, True])
def test_independent_trainers_share_one_complete_conversion(tmp_path, owned):
    source = tmp_path / "source"
    source.mkdir()
    save_file({"original.weight": torch.ones(2)}, source / "model.safetensors")
    root = tmp_path / "owned-cache" if owned else source
    barrier = Barrier(2)
    conversions = []

    def convert(state):
        conversions.append(1)
        _convert(state)

    def prepare():
        barrier.wait(timeout=5)
        return ensure_converted_weights(
            source, "prime", convert, {"converted.weight"}, cache_root=root if owned else None
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.submit(prepare), pool.submit(prepare)
        assert first.result(timeout=10) == second.result(timeout=10)
    assert len(conversions) == 1
    torch.testing.assert_close(load_state_dict(root / "prime")["converted.weight"], torch.ones(2), atol=0, rtol=0)


@pytest.mark.parametrize("index", [None, "malformed", "missing-shard", "wrong-key"])
def test_incomplete_shard_index_is_rebuilt(tmp_path, index):
    import json

    save_file({"original.weight": torch.ones(2)}, tmp_path / "model.safetensors")
    destination = tmp_path / "prime"
    destination.mkdir()
    save_file({"converted.weight": torch.ones(2)}, destination / "model-00001-of-00002.safetensors")
    save_file({"extra.weight": torch.ones(2)}, destination / "model-00002-of-00002.safetensors")
    if index is not None:
        mapping = {
            "converted.weight": "missing.safetensors"
            if index == "missing-shard"
            else "model-00001-of-00002.safetensors",
            "wrong.weight" if index == "wrong-key" else "extra.weight": "model-00002-of-00002.safetensors",
        }
        (destination / "model.safetensors.index.json").write_text(
            "broken JSON" if index == "malformed" else json.dumps({"weight_map": mapping})
        )
    ensure_converted_weights(tmp_path, "prime", _convert, {"converted.weight"})
    assert list(destination.glob("*.safetensors")) == [destination / "model.safetensors"]
    assert not (destination / "model.safetensors.index.json").exists()


def test_complete_cache_needs_no_write_or_conversion(tmp_path, monkeypatch):
    destination = tmp_path / "prime"
    destination.mkdir()
    save_file({"converted.weight": torch.ones(2)}, destination / "model.safetensors")
    original_open = Path.open

    def readonly_open(path, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wa+"):
            raise PermissionError("read-only snapshot")
        return original_open(path, mode, *args, **kwargs)

    def unexpected_conversion(state):
        pytest.fail("complete cache was converted again")

    monkeypatch.setattr(Path, "open", readonly_open)
    owned = tmp_path / "unused-owned-cache"
    assert (
        ensure_converted_weights(tmp_path, "prime", unexpected_conversion, {"converted.weight"}, cache_root=owned)
        == destination
    )
    assert not owned.exists()


def test_owned_conversion_rebuilds_stale_cache_without_writing_readonly_hf_source(tmp_path, monkeypatch):
    source, owned = tmp_path / "readonly-source", tmp_path / "owned-cache"
    source.mkdir()
    original = torch.arange(4, dtype=torch.float32)
    save_file({"original.weight": original}, source / "model.safetensors")
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    destination = owned / "prime"
    destination.mkdir(parents=True)
    (destination / "model.safetensors").write_bytes(b"interrupted stale cache")
    original_open = Path.open

    def readonly_open(path, mode="r", *args, **kwargs):
        if path.is_relative_to(source) and any(flag in mode for flag in "wa+"):
            raise PermissionError("read-only pinned base")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", readonly_open)
    assert ensure_converted_weights(source, "prime", _convert, {"converted.weight"}, cache_root=owned) == destination
    torch.testing.assert_close(load_state_dict(destination)["converted.weight"], original, atol=0, rtol=0)
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before
    assert not list(owned.glob(".prime-conversion-*/"))
    assert not list(owned.glob(".prime-incomplete-*/"))


def _pin_source(source):
    from prime_rl.utils.elastic_execution.storage import artifact_manifest

    paths = sorted(
        path.relative_to(source).as_posix()
        for path in source.rglob("*")
        if path.is_file() and path.name != ".asset.json"
    )
    files = artifact_manifest(source, paths, identity={"source": "fixture"}, required_identity=("source",))["files"]
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    (source / ".asset.json").write_text(
        json.dumps({"kind": "elastic_model_asset", "content_sha256": digest, "files": files})
    )
    return digest


@pytest.fixture
def managed_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    save_file({"original.weight": torch.arange(4, dtype=torch.float32)}, source / "model.safetensors")
    digest = _pin_source(source)
    context_file = tmp_path / "context.json"
    context_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_uid": "run",
                "attempt_uid": "attempt",
                "term": 1,
                "generation": 0,
                "slot_uid": "slot",
                "pod_uid": "pod",
                "incarnation": "trainer-0",
                "role": "trainer",
                "control_dir": str(tmp_path / "control"),
                "canonical_dir": str(tmp_path / "canonical"),
                "checkpoint_dir": str(tmp_path / "checkpoints"),
                "scratch_dir": str(tmp_path / "scratch" / "trainer"),
                "conversion_cache_dir": str(tmp_path / "scratch" / "weight-conversions"),
                "conversion_code_sha256": "a" * 64,
                "conversion_source_ids": {str(source): digest},
                "restored_step": 0,
                "seed": 0,
                "deadline": 1000,
            }
        )
    )
    monkeypatch.setenv("PRIME_ELASTIC_CONTEXT", str(context_file))
    return source, context_file


def test_managed_cache_key_binds_canonical_base_and_expected_content(managed_source, tmp_path):
    source, context_file = managed_source
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    first = managed_conversion_cache_root(source)
    assert first == managed_conversion_cache_root(alias)
    (source / ".asset.json").write_text(json.dumps({"kind": "elastic_model_asset", "content_sha256": "b" * 64}))
    with pytest.raises(ValueError, match="pinned base content"):
        managed_conversion_cache_root(source)
    assert not first.exists()


def test_managed_owned_cache_reuse_verifies_bytes_and_keeps_input_unchanged(managed_source):
    source, _ = managed_source
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in source.iterdir()}
    root = managed_conversion_cache_root(source)
    destination = ensure_converted_weights(source, "prime", _convert, {"converted.weight"}, cache_root=root)
    manifest = json.loads((destination / ".conversion.json").read_text())
    assert {entry["path"] for entry in manifest["files"]} == {"model.safetensors"}
    payload = destination / "model.safetensors"
    payload.chmod(0o600)
    payload.write_bytes(b"corrupted cache")
    assert ensure_converted_weights(source, "prime", _convert, {"converted.weight"}, cache_root=root) == destination
    torch.testing.assert_close(
        load_state_dict(destination)["converted.weight"], torch.arange(4, dtype=torch.float32), atol=0, rtol=0
    )
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in source.iterdir()} == before


def test_managed_cache_binds_helpers_through_the_complete_source_identity(managed_source):
    source, context_file = managed_source
    root = managed_conversion_cache_root(source)
    original = ensure_converted_weights(source, "prime", _convert, {"converted.weight"}, cache_root=root)
    context = json.loads(context_file.read_text())
    context["conversion_code_sha256"] = "b" * 64
    context_file.write_text(json.dumps(context))
    changed = ensure_converted_weights(source, "prime", _convert, {"converted.weight"}, cache_root=root)
    assert original != changed and original.is_dir() and changed.is_dir()
    torch.testing.assert_close(
        load_state_dict(changed)["converted.weight"], torch.arange(4, dtype=torch.float32), atol=0, rtol=0
    )


def test_managed_does_not_reuse_source_cache_missing_from_input_inventory(managed_source):
    source, _ = managed_source
    unpinned = source / "prime"
    unpinned.mkdir()
    save_file({"converted.weight": torch.full((4,), 99.0)}, unpinned / "model.safetensors")
    destination = ensure_converted_weights(
        source, "prime", _convert, {"converted.weight"}, cache_root=managed_conversion_cache_root(source)
    )
    assert destination != unpinned
    torch.testing.assert_close(
        load_state_dict(destination)["converted.weight"], torch.arange(4, dtype=torch.float32), atol=0, rtol=0
    )


@pytest.mark.parametrize("escape", ["output-root", "source-cache", "output-entry"])
def test_managed_symlink_escape_is_rejected(managed_source, tmp_path, escape):
    source, context_file = managed_source
    outside = tmp_path / "outside"
    outside.mkdir()
    if escape == "output-root":
        context = json.loads(context_file.read_text())
        link = tmp_path / "cache-link"
        link.symlink_to(outside, target_is_directory=True)
        context["conversion_cache_dir"] = str(link / "nested")
        context_file.write_text(json.dumps(context))
    elif escape == "source-cache":
        (source / "prime").symlink_to(outside, target_is_directory=True)
    else:
        destination = ensure_converted_weights(
            source, "prime", _convert, {"converted.weight"}, cache_root=managed_conversion_cache_root(source)
        )
        destination.rename(outside / "original")
        destination.symlink_to(outside / "original", target_is_directory=True)
    before = {p.relative_to(outside).as_posix(): p.read_bytes() for p in outside.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="symlink"):
        ensure_converted_weights(
            source, "prime", _convert, {"converted.weight"}, cache_root=managed_conversion_cache_root(source)
        )
    assert {p.relative_to(outside).as_posix(): p.read_bytes() for p in outside.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("pin_timing", ["before", "during"])
def test_managed_source_cache_is_reused_while_serving_pins_it(managed_source, monkeypatch, pin_timing):
    from prime_rl.trainer.weights import managed_conversion_selection
    from prime_rl.utils.elastic_execution.pool import PolicyMembershipPool
    from prime_rl.utils.elastic_execution.storage import atomic_json, sha256_file

    source, context_file = managed_source
    destination = source / "prime"
    destination.mkdir()
    save_file({"converted.weight": torch.arange(4, dtype=torch.float32)}, destination / "model.safetensors")
    context = json.loads(context_file.read_text())
    context["conversion_source_ids"][str(source)] = _pin_source(source)
    context_file.write_text(json.dumps(context))
    identity = {
        **{key: context[key] for key in ("run_uid", "attempt_uid", "term", "generation")},
        "kind": "base",
        "base_model": str(source),
        "step": 0,
    }
    manifest_path = context_file.with_name("base-manifest.json")
    atomic_json(
        manifest_path,
        {"schema_version": 1, "identity": identity, "files": json.loads((source / ".asset.json").read_text())["files"]},
    )
    pool = PolicyMembershipPool(context, str(source), None)
    artifact = {
        **identity,
        "path": str(source),
        "manifest_path": str(manifest_path),
        "sha256": sha256_file(manifest_path),
    }
    if pin_timing == "before":
        pool._pin_artifact(artifact)
    else:
        original = hashlib.file_digest
        shard_inode = (destination / "model.safetensors").stat().st_ino

        def pin_during_read(stream, algorithm):
            digest = original(stream, algorithm)
            if os.fstat(stream.fileno()).st_ino == shard_inode and not pool.pins:
                pool._pin_artifact(artifact)
            return digest

        monkeypatch.setattr(hashlib, "file_digest", pin_during_read)
    root = managed_conversion_cache_root(source)
    assert ensure_converted_weights(source, "prime", _convert, {"converted.weight"}, cache_root=root) == destination
    assert (destination / "model.safetensors").stat().st_nlink == 2
    selected = {"path": str(destination), "sha256": sha256_file(source / ".asset.json")}
    assert managed_conversion_selection(source, "prime", _convert, {"converted.weight"}, selected) == destination
    assert not root.exists()
    # A writer through another hardlink still cannot substitute its data for the pinned source.
    (pool.pins[artifact["sha256"]] / "prime/model.safetensors").write_bytes(b"damaged weights")
    with pytest.raises(ValueError, match="Artifact size/hash mismatch"):
        ensure_converted_weights(source, "prime", _convert, {"converted.weight"}, cache_root=root)


def test_managed_generated_cache_rejects_hardlinked_output(managed_source, tmp_path):
    source, _ = managed_source
    root = managed_conversion_cache_root(source)
    destination = ensure_converted_weights(source, "prime", _convert, {"converted.weight"}, cache_root=root)
    os.link(destination / "model.safetensors", tmp_path / "other-reader")
    with pytest.raises(ValueError, match="unaliased"):
        ensure_converted_weights(source, "prime", _convert, {"converted.weight"}, cache_root=root)


def _convert_extra(state):
    _convert(state)
    state["extra.weight"] = torch.ones(2)


def test_managed_cache_fingerprints_converter_and_required_keys(managed_source):
    source, _ = managed_source
    root = managed_conversion_cache_root(source)
    first = ensure_converted_weights(source, "prime", _convert_extra, {"converted.weight"}, cache_root=root)
    second = ensure_converted_weights(
        source, "prime", _convert_extra, {"converted.weight", "extra.weight"}, cache_root=root
    )
    third = ensure_converted_weights(source, "prime", _convert, {"converted.weight"}, cache_root=root)
    assert len({first, second, third}) == 3


def _kill_conversion(state):
    if os.environ.get("PRIME_TEST_KILL_CONVERSION") == "1":
        os._exit(73)
    _convert(state)


def test_killed_managed_converter_releases_lock_and_recovers_unique_partial(managed_source, monkeypatch):
    source, _ = managed_source
    root = managed_conversion_cache_root(source)
    monkeypatch.setenv("PRIME_TEST_KILL_CONVERSION", "1")
    worker = multiprocessing.get_context("fork").Process(
        target=ensure_converted_weights,
        args=(source, "prime", _kill_conversion, {"converted.weight"}),
        kwargs={"cache_root": root},
    )
    worker.start()
    worker.join(timeout=10)
    if worker.is_alive():
        worker.kill()
        worker.join()
    assert worker.exitcode == 73
    assert list(root.rglob(".prime-conversion-*"))
    monkeypatch.delenv("PRIME_TEST_KILL_CONVERSION")
    destination = ensure_converted_weights(source, "prime", _kill_conversion, {"converted.weight"}, cache_root=root)
    torch.testing.assert_close(
        load_state_dict(destination)["converted.weight"], torch.arange(4, dtype=torch.float32), atol=0, rtol=0
    )
    assert not list(root.rglob(".prime-conversion-*"))


def test_rank_zero_conversion_error_is_broadcast_without_private_error_text(managed_source, monkeypatch):
    source, _ = managed_source
    broadcast = []

    def fail(*args, **kwargs):
        raise OSError("private fixture path must not enter collective error")

    monkeypatch.setattr("prime_rl.trainer.weights.ensure_converted_weights", fail)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", lambda value, src: broadcast.extend(value))
    with pytest.raises(RuntimeError, match="Managed weight conversion failed: OSError"):
        prepare_managed_conversion(source, "prime", _convert, {"converted.weight"}, is_master=True)
    assert broadcast == [{"ok": False, "error": "OSError"}]


def test_managed_peer_missing_attestation_fails_collectively_before_dcp(managed_source, monkeypatch):
    source, _ = managed_source
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", lambda value, src: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda errors, local: errors.__setitem__(slice(None), [local, "FileNotFoundError"]),
    )
    with pytest.raises(RuntimeError, match="one or more ranks"):
        prepare_managed_conversion(source, "prime", _convert, {"converted.weight"}, is_master=True)


def test_normal_qwen3_converter_preserves_cpu_tensors_and_hf_metadata_in_owned_cache(tmp_path):
    from prime_rl.trainer.models.qwen3.modeling_qwen3 import Qwen3PreTrainedModel

    source = tmp_path / "source"
    source.mkdir()
    weights = {
        "model.embed_tokens.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "lm_head.weight": torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
    }
    save_file(weights, source / "model.safetensors", metadata={"format": "pt"})
    before = (source / "model.safetensors").read_bytes()
    destination = ensure_converted_weights(
        source,
        "prime",
        Qwen3PreTrainedModel.convert_to_prime,
        set(weights),
        cache_root=tmp_path / "owned",
    )
    with safe_open(destination / "model.safetensors", framework="pt", device="cpu") as handle:
        assert handle.metadata() == {"format": "pt"}
        assert set(handle.keys()) == {"model.embed_tokens.weight", "lm_head.weight"}
        for name, expected in weights.items():
            torch.testing.assert_close(handle.get_tensor(name), expected, atol=0, rtol=0)
    assert list(source.iterdir()) == [source / "model.safetensors"]
    assert (source / "model.safetensors").read_bytes() == before
