"""Portable byte/owner/path contracts; real Torch consumption is the Linux probe."""

import copy
import errno
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from internal.elastic_run import recovery
from internal.elastic_run.assets import materialize_file, materialize_model
from internal.elastic_run.fixed_export import (
    _cpu_validation_attention,
    materialize_fixed_assets,
    normalize_fixed_assets,
    validate_source_assets,
)
from internal.elastic_run.recovery import _check_export_destination
from prime_rl.utils.elastic_execution import storage
from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, sha256_file


def _export_cli_patches(fixed_export, export_fixed, request):
    from internal.elastic_run import native

    return (
        patch.object(recovery, "validate_bundle", return_value={"request": request, "step": 3}),
        patch.object(recovery, "export_source_owners", return_value=[]),
        patch.object(recovery, "export_fixed", side_effect=export_fixed),
        patch.object(native, "_source_proof"),
        patch.object(fixed_export, "OrdinaryConsumer"),
    )


def _fixed_export_module():
    from internal.elastic_run import fixed_export

    return fixed_export


@pytest.mark.parametrize(
    ("request_", "refused"),
    [
        ({"deployment": {"type": "multi_node"}}, True),
        ({"deployment": {"type": "multi_node"}, "slurm": {}}, False),
        ({"inference": {"kv_cache_offload": {"type": "mooncake"}}}, True),
        ({"deployment": {"type": "single_node"}}, False),
        ({}, False),
    ],
)
def test_slurm_less_ordinary_target_is_refused_before_any_copy_and_cli_exits_2(tmp_path, capsys, request_, refused):
    fixed_export = _fixed_export_module()
    copies = []
    receipt = tmp_path / "receipt.json"
    atomic_json(receipt, {"run_uid": "run", "attempt_uid": "attempt"})
    argv = ["export", "--bundle", str(tmp_path / "bundle.json"), "--bundle-sha256", "0" * 64]
    argv += ["--output", str(tmp_path / "fixed"), "--source-receipt", str(receipt)]
    argv += ["--max-state-bytes", "1", "--timeout-seconds", "1"]
    runtime = tmp_path / "runtime.json"
    atomic_json(runtime, {"runtime_id": "test"})
    argv += ["--runtime", str(runtime)]
    patches = _export_cli_patches(fixed_export, lambda *a, **k: copies.append(a) or {"published": True}, request_)
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        code = fixed_export.main(argv)
    out = capsys.readouterr().out
    assert "Traceback" not in out
    if refused:
        assert code == 2 and copies == [] and '"phase": "INVALID_REQUEST"' in out and "Slurm" in out
    else:
        assert code == 0 and len(copies) == 1


def test_failed_export_after_preflight_is_one_json_line_with_exit_1(tmp_path, capsys):
    fixed_export = _fixed_export_module()
    receipt = tmp_path / "receipt.json"
    atomic_json(receipt, {"run_uid": "run", "attempt_uid": "attempt"})
    argv = ["export", "--bundle", str(tmp_path / "b"), "--bundle-sha256", "0" * 64, "--output", str(tmp_path / "f")]
    argv += ["--source-receipt", str(receipt), "--max-state-bytes", "1", "--timeout-seconds", "1"]
    runtime = tmp_path / "runtime.json"
    atomic_json(runtime, {"runtime_id": "test"})
    argv += ["--runtime", str(runtime)]
    patches = _export_cli_patches(fixed_export, ValueError("Ordinary CPU checkpoint consumption failed"), {})
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        assert fixed_export.main(argv) == 1
    out = capsys.readouterr().out
    assert '"phase": "EXPORT_FAILED"' in out and "Traceback" not in out


@pytest.mark.parametrize(
    "transport,replicas,provenance,override,refusal",
    [
        (None, 1, True, None, None),
        (None, 4, True, None, None),
        ("nccl", 4, True, "valid", None),
        ("filesystem", 1, True, None, "filesystem transport"),
        (None, 4, False, None, "lacks evidence"),
        ("nccl", 4, True, "invalid", "SGLang serves"),
        ("nccl", 4, True, "partial_admin", "distinct admin endpoint"),
        ("nccl", 4, True, "duplicate_alias", "distinct admin endpoint"),
        ("nccl", 4, True, "wrong_port", "distinct admin endpoint"),
        ("nccl", 4, True, "other_host", "distinct admin endpoint"),
        ("nccl", 4, True, "admin_prefix", "distinct admin endpoint"),
        ("nccl", 4, True, "protected_admin", "does not allow admin endpoints"),
        ("nccl", 4, True, "protected_existing_admin", "does not allow admin endpoints"),
        ("nccl", 1, True, "missing_assets", "attested model/tokenizer asset bindings"),
    ],
)
def test_fixed_sglang_export_preserves_verified_transport_and_rebinds_every_tp_group(
    tmp_path, monkeypatch, transport, replicas, provenance, override, refusal
):
    from internal.elastic_run import fixed_export, native
    from internal.elastic_run.planner import native_science_fingerprint
    from internal.elastic_run.profile import execution_leaves, mesh_intent
    from prime_rl.configs.rl import RLConfig

    authored = {
        "elastic_execution": True,
        "model": {"name": "Qwen/Qwen3.5-4B"},
        "trainer": {"loss": {"ema_kl": {"coefficient": 0.01, "decay": 0.95}}},
        "orchestrator": {},
        "inference": {"backend": "sglang", "server": {"host": "::", "port": 8100}},
        "deployment": {
            "type": "single_node",
            "gpus_per_node": 8,
            "num_train_gpus": 8 - replicas,
            "num_infer_gpus": replicas,
        },
    }
    if transport:
        authored["weight_broadcast"] = {"type": transport}
    if override == "protected_existing_admin":
        authored["orchestrator"] = {"model": {"client": {"admin_base_url": ["http://source:8100"]}}}
    config = RLConfig.model_validate(authored)
    request = config.model_dump(mode="json")
    mesh = mesh_intent(config) if provenance else None
    leaves = execution_leaves(request)
    if override in ("protected_admin", "protected_existing_admin"):
        leaves = tuple(leaf for leaf in leaves if leaf != ("orchestrator", "model", "client", "admin_base_url", "*"))
    science = native_science_fingerprint(request, leaves)
    bundle = {
        "request": request,
        "step": 3,
        "asset_bindings": [{"config_path": ["inference", "model", "name"], "mapped": config.inference.model.name}],
        "execution_leaves": [list(leaf) for leaf in leaves],
        "value_selection": {"mode": "fresh"},
        "run_uid": "run",
        "attempt_uid": "attempt",
    }
    if override == "missing_assets" or not provenance:
        del bundle["asset_bindings"]
    urls = [f"http://[::1]:{8100 + index}/v1" for index in range(replicas)]
    endpoints = None
    admin_urls = [url.removesuffix("/v1") for url in urls]
    admin_cases = {
        # Global NCCL offsets follow admin list order. Every TP group may take any distinct offset.
        "valid": [url.replace("::1", "0:0:0:0:0:0:0:1") + "/v1/" for url in reversed(admin_urls)],
        "partial_admin": admin_urls[:1],
        "duplicate_alias": [*admin_urls[:-1], admin_urls[0] + "/./v1"],
        "wrong_port": [*admin_urls[:-1], "http://[::1]:9999"],
        "other_host": [*admin_urls[:-1], admin_urls[-1].replace("[::1]", "elsewhere")],
        "admin_prefix": [*admin_urls[:-1], admin_urls[-1] + "/other/v1"],
        "protected_admin": admin_urls,
        "protected_existing_admin": admin_urls,
    }
    if override in admin_cases:
        endpoints = [
            {"config_path": ["orchestrator", "model", "client", "admin_base_url"], "value": admin_cases[override]}
        ]
    elif override == "invalid":
        endpoints = [
            {"config_path": ["orchestrator", "model", "client", "base_url"], "value": ["http://elsewhere:8000/v1"]}
        ]
    copied = []

    def consume(bundle_ref, root, data, consumer, **kwargs):
        copied.append(root)
        defaults = fixed_export.checkpoint_defaults()
        fixed = fixed_export.build_fixed_request(
            data, bundle, root, [], defaults, endpoints=consumer.endpoints, implicit_nccl=consumer.implicit_nccl
        )
        resolved = RLConfig.model_validate(fixed)
        assert resolved.trainer.weight_broadcast.receiver_backend == "sglang"
        assert resolved.trainer.weight_broadcast.inference_world_size == replicas
        assert resolved.orchestrator.model.client.base_url == urls
        if override == "valid":
            assert resolved.orchestrator.model.client.admin_base_url == admin_cases[override]
        assert resolved.trainer.loss == config.trainer.loss
        assert resolved.trainer.ckpt.resume_step == 3
        comparison = recovery.checkpoint_comparison_request(data, fixed, defaults, step=3)
        normalized = fixed_export.normalize_fixed_sglang_request(bundle, comparison, mesh)
        assert native_science_fingerprint(normalized, leaves) == science
        if transport is None:
            tampered = {**fixed, "weight_broadcast": {"type": "nccl", "quantize_in_weight_transfer": True}}
            with pytest.raises(ValueError, match="implicit NCCL conversion"):
                fixed_export.normalize_fixed_sglang_request(bundle, tampered, mesh)
        return resolved

    monkeypatch.setattr(recovery, "validate_bundle", lambda *a, **kw: bundle)
    monkeypatch.setattr(recovery, "_closure", lambda *a: {"mesh_intent": mesh})
    monkeypatch.setattr(native, "_source_proof", lambda site: {})
    monkeypatch.setattr(native, "validate_resume_source", lambda *a: None)
    monkeypatch.setattr(recovery, "export_fixed", consume)
    args = dict(
        site={"python": "/qualified/python", "source_root": "/qualified/source"},
        source_proof_resolver=lambda *a: None,
        max_state_bytes=1,
        timeout_seconds=1,
        endpoints=endpoints,
    )
    if refusal is None:
        fixed_export.export_ordinary({}, tmp_path / "fixed", **args)
        assert len(copied) == 1
    else:
        with pytest.raises(fixed_export.ExportRequestError, match=refusal):
            fixed_export.export_ordinary({}, tmp_path / "fixed", **args)
        assert not copied
        if override in admin_cases:
            fixed = fixed_export.build_fixed_request(
                request, bundle, tmp_path / "fixed", [], fixed_export.checkpoint_defaults(), endpoints=endpoints
            )
            with pytest.raises(fixed_export.ExportRequestError, match=refusal):
                fixed_export.normalize_fixed_sglang_request(bundle, fixed, mesh)
    assert native_science_fingerprint(request, leaves) == science


@pytest.mark.parametrize(
    ("transport", "provenance", "refusal"),
    [
        ("nccl", True, None),
        (None, True, None),
        ("filesystem", True, "filesystem transport"),
        (None, False, "lacks evidence"),
    ],
)
def test_sglang_multi_node_ordinary_target_uses_slurm_listener_discovery(tmp_path, transport, provenance, refusal):
    from internal.elastic_run import fixed_export
    from internal.elastic_run.profile import execution_leaves, mesh_intent
    from prime_rl.configs.rl import RLConfig

    authored = {
        "elastic_execution": True,
        "trainer": {},
        "orchestrator": {},
        "inference": {"backend": "sglang", "parallel": {"tp": 2}},
        "deployment": {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 1, "gpus_per_node": 4},
    }
    if transport is not None:
        authored["weight_broadcast"] = {"type": transport}
    native = RLConfig.model_validate(authored)
    request = native.model_dump(mode="json")
    # Native Elastic currently emits Slurm-less requests. A certificate carrying an ordinary
    # Slurm target gets its actual hostnames on the allocation, after export.
    request["slurm"] = {}
    mesh = mesh_intent(native) if provenance else None
    bundle = {
        "step": 3,
        "request": request,
        "execution_leaves": list(map(list, execution_leaves(request))),
        "value_selection": {"mode": "fresh"},
        "asset_bindings": [{"config_path": ["inference", "model", "name"], "mapped": native.inference.model.name}],
    }
    if refusal:
        with pytest.raises(fixed_export.ExportRequestError, match=refusal):
            fixed_export._plan_fixed_sglang(bundle, tmp_path, mesh, None)
        return
    endpoints, implicit = fixed_export._plan_fixed_sglang(bundle, tmp_path, mesh, None)
    fixed = fixed_export.build_fixed_request(
        request, bundle, tmp_path, [], fixed_export.checkpoint_defaults(), endpoints=endpoints, implicit_nccl=implicit
    )
    config = RLConfig.model_validate(fixed)
    assert config.trainer.weight_broadcast.inference_world_size == 4
    assert config.orchestrator.weight_broadcast.endpoint_tp == 2
    assert config.slurm.template_path.name == "multi_node_rl.sbatch.j2"


def test_unsupported_directory_rename_exclusively_claims_and_publishes_headers_last(tmp_path):
    stage, destination = tmp_path / "staged", tmp_path / "fixed"
    stage.mkdir()
    (stage / "checkpoints").mkdir()
    (stage / "checkpoints" / "state").write_bytes(b"complete saved state")
    (stage / "request.json").write_text("{}")
    real_link = os.link
    moved = []

    def move(source, target, **kwargs):
        if Path(source).is_relative_to(stage):
            assert (destination / ".prime-values-elastic.json").is_file()
            moved.append(Path(source).name)
        return real_link(source, target, **kwargs)

    with patch.object(recovery, "_rename_noreplace", side_effect=OSError(errno.EINVAL, "FUSE")):
        with patch.object(recovery.os, "link", side_effect=move):
            recovery._rename_unused(stage, destination)
        assert moved == ["state", "request.json"]
        assert {path.name for path in destination.iterdir()} == {"checkpoints", "request.json"}
        assert (destination / "checkpoints/state").read_bytes() == b"complete saved state"
        stage.mkdir()
        (stage / "foreign-replacement").write_bytes(b"must never publish")
        with pytest.raises(FileExistsError):
            recovery._rename_unused(stage, destination)
        assert not (destination / "foreign-replacement").exists()


def test_interrupted_claim_never_exposes_request_or_becomes_reusable(tmp_path):
    stage, destination = tmp_path / "staged", tmp_path / "fixed"
    stage.mkdir()
    (stage / "payload").write_bytes(b"state")
    (stage / "request.json").write_text("{}")
    with patch.object(recovery, "_rename_noreplace", side_effect=OSError(errno.EOPNOTSUPP, "FUSE")):
        with patch.object(recovery, "verify_artifact_manifest", side_effect=InterruptedError("injected interruption")):
            with pytest.raises(InterruptedError):
                recovery._rename_unused(stage, destination)
        assert (destination / ".prime-values-elastic.json").is_file()
        assert not (destination / "request.json").exists()
        with pytest.raises(FileExistsError):
            recovery._rename_unused(stage, destination)


@pytest.mark.parametrize(
    "kernel,expected",
    [(k, "sdpa") for k in ("auto", "flash_attention_2", "flash_attention_3", "flash_attention_4")]
    + [("sdpa", None), ("eager", None)],
)
def test_only_gpu_only_attention_kernels_get_a_cpu_validation_kernel(kernel, expected):
    # The declared config itself is passed on and validated; only the kernel name is chosen here.
    assert _cpu_validation_attention(SimpleNamespace(attn=kernel)) == expected


class FixedExportContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "installed/model"
        self.source.mkdir(parents=True)
        (self.source / "config.json").write_text("{}")
        (self.source / "model.safetensors").write_bytes(b"byte-level fixture only")
        (self.source / "tokenizer.json").write_text("{}")
        self.site = {
            "model_paths": {"owner/Qwen3-4B": str(self.source)},
            "trusted_read_roots": [str(self.root / "installed")],
            "limits": {"storage_reserve_bytes": 0},
        }
        self.identity = {"run_uid": "run", "attempt_uid": "A", "term": 1, "generation": 0}
        self.asset = materialize_model(
            "owner/Qwen3-4B", logical_root=self.root / "logical", site=self.site, identity=self.identity
        )
        self.bundle = {
            "request": {
                "trainer": {
                    "model": {"name": "owner/Qwen3-4B"},
                    "tokenizer": {"name": "owner/Qwen3-4B"},
                    "loss": {"coefficient": 0.25},
                },
                "value_function": {"tokenizer_name": "owner/Qwen3-4B"},
            },
            "asset_bindings": [],
        }
        for path, kind in (
            (["trainer", "model", "name"], "model"),
            (["trainer", "tokenizer", "name"], "tokenizer"),
            (["value_function", "tokenizer_name"], "tokenizer"),
        ):
            self.bundle["asset_bindings"].append(
                {
                    "config_path": path,
                    "kind": kind,
                    "configured": "owner/Qwen3-4B",
                    "mapped": self.asset["path"],
                    "content_identity": self.asset["content_sha256"],
                    "ref": self.asset,
                }
            )
        self.stage = self.root / "stage"
        self.stage.mkdir()
        self.destination = self.root / "fixed"

    def test_shared_model_tokenizer_owner_rows_hash_payload_once_per_validation(self):
        with patch.object(storage, "_digest", wraps=storage._digest) as digest:
            assert len(validate_source_assets(self.bundle)) == 3
            assert sum(Path(call.args[0]).name == "model.safetensors" for call in digest.call_args_list) == 1
            assert len(validate_source_assets(self.bundle)) == 3
            assert sum(Path(call.args[0]).name == "model.safetensors" for call in digest.call_args_list) == 2

    def test_live_memo_pass_never_replaces_the_fresh_export_verification(self):
        from internal.elastic_run.verified import VerificationMemo

        memo = VerificationMemo(clock=lambda: time.time() + 60)
        payload = Path(self.asset["path"]) / "model.safetensors"
        with patch.object(storage, "_digest", wraps=storage._digest) as digest:
            for _ in range(2):  # owner certification passes, through the budgeted memo
                assert len(validate_source_assets(self.bundle, verify=memo.verify)) == 3
            assert not any(Path(call.args[0]) == payload for call in digest.call_args_list)
            materialize_fixed_assets(self.stage, self.destination, self.bundle)
            # The real export reads the pinned source in full again, independently of the memo.
            assert any(Path(call.args[0]) == payload for call in digest.call_args_list)

    def test_only_byte_verified_registered_asset_aliases_normalize(self):
        bindings = materialize_fixed_assets(self.stage, self.destination, self.bundle)
        candidate = copy.deepcopy(self.bundle["request"])
        for entry in bindings:
            owner = candidate
            for key in entry["config_path"][:-1]:
                owner = owner[key]
            owner[entry["config_path"][-1]] = entry["target"]
        candidate["trainer"]["loss"]["coefficient"] = 0.5
        normalized = normalize_fixed_assets(self.bundle, candidate, bindings, self.stage, self.destination)
        self.assertEqual(normalized["trainer"]["model"]["name"], "owner/Qwen3-4B")
        self.assertEqual(normalized["trainer"]["loss"]["coefficient"], 0.5)
        self.assertTrue(Path(bindings[0]["target"]).name.startswith("Qwen3-4B-"))
        (self.stage / bindings[0]["relative_payload"] / "model.safetensors").write_bytes(b"damaged copy")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            normalize_fixed_assets(self.bundle, candidate, bindings, self.stage, self.destination)

    def test_missing_unknown_and_traversal_bindings_reject(self):
        bad = copy.deepcopy(self.bundle)
        bad["asset_bindings"].pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_source_assets(bad)
        bad = copy.deepcopy(self.bundle)
        bad["asset_bindings"][0]["config_path"] = ["trainer", "loss", "kwargs", "model", "name"]
        with self.assertRaisesRegex(ValueError, "Unknown/duplicate"):
            validate_source_assets(bad)
        bindings = materialize_fixed_assets(self.stage, self.destination, self.bundle)
        bindings[0]["relative_target"] = "../outside"
        with self.assertRaisesRegex(ValueError, "exact owner-backed"):
            normalize_fixed_assets(self.bundle, self.bundle["request"], bindings, self.stage, self.destination)

    def test_template_file_materialization_is_regular_byte_pinned_and_protected(self):
        template = self.root / "installed/chat.jinja"
        template.write_text("{{ messages }}\n")
        self.site["asset_paths"] = {"chat.jinja": str(template)}
        artifact = materialize_file(
            "chat.jinja", logical_root=self.root / "logical", site=self.site, identity=self.identity
        )
        payload = Path(artifact["path"]) / artifact["filename"]
        self.assertEqual(payload.read_bytes(), template.read_bytes())
        self.assertNotEqual(payload.stat().st_ino, template.stat().st_ino)
        self.assertEqual(artifact["content_sha256"], sha256_file(template))
        self.bundle["request"]["trainer"]["tokenizer"]["chat_template"] = "chat.jinja"
        self.bundle["asset_bindings"].append(
            {
                "config_path": ["trainer", "tokenizer", "chat_template"],
                "kind": "file",
                "configured": "chat.jinja",
                "mapped": str(payload),
                "content_identity": artifact["content_sha256"],
                "ref": artifact,
            }
        )
        self.assertEqual(len(validate_source_assets(self.bundle)), 4)
        payload.write_text("changed owned file")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            validate_source_assets(self.bundle)
        self.assertEqual(template.read_text(), "{{ messages }}\n")

    def test_every_physical_source_and_managed_destination_is_isolated(self):
        sources = {}
        for name in ("trainer", "orchestrator", "policy", "value"):
            path = self.root / name / "payload"
            path.mkdir(parents=True)
            (path / "data").write_bytes(name.encode())
            manifest_path = self.root / name / "manifest.json"
            manifest = artifact_manifest(path, ["data"], identity={**self.identity, "base_model": str(self.source)})
            atomic_json(manifest_path, manifest)
            sources[name] = {
                "path": str(path),
                "manifest_path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
            }
        bundle = {
            "attempt_root": str(self.root / "logical/attempts/A"),
            **{key: sources[key] for key in ("trainer", "orchestrator", "policy")},
            "value_selection": {"mode": "checkpoint", "ref": sources["value"]},
        }
        for ref in sources.values():
            with self.assertRaisesRegex(ValueError, "overlaps"):
                _check_export_destination(Path(ref["path"]) / "fixed", bundle)
        managed = self.root / "other-managed"
        managed.mkdir()
        (managed / ".prime-values-elastic.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "managed elastic"):
            _check_export_destination(managed / "new-unused-fixed", bundle)
        self.assertFalse((managed / "new-unused-fixed").exists())
        _check_export_destination(self.destination, bundle)


if __name__ == "__main__":
    unittest.main()
