"""Immutable owner tuples, branch selection and offline no-clobber conversion."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from internal.elastic_run.planner import semantic_fingerprint
from internal.elastic_run.recovery import certify_bundle, export_fixed, select_bundle, validate_bundle
from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, read_json, sha256_file
from prime_rl.utils.elastic_execution.value import ValueExecution

LEAVES = (
    ("elastic_execution",),
    ("output_dir",),
    ("trainer", "output_dir"),
    ("trainer", "ckpt", "resume_step"),
    ("trainer", "ckpt", "output_dir"),
    ("orchestrator", "output_dir"),
    ("orchestrator", "ckpt", "resume_step"),
    ("orchestrator", "client", "base_url", "*"),
    ("env_vars", "PRIME_ELASTIC_CONTEXT"),
    ("value_function", "output_dir"),
    ("value_function", "ckpt", "resume_step"),
)
INVENTORY = [{"name": "ema_reference", "schema_version": 1, "implementation": "owner.EMAReference"}]


def closed(run, attempt):
    return {
        "schema_version": 1,
        "run_uid": run,
        "attempt_uid": attempt,
        "outcome": {"status": "RUN_CANCELLED"},
        "cleanup": {
            "status": "RELEASED",
            "proof": {
                "all_creators_fenced": True,
                "all_intents_settled": True,
                "no_live_processes": True,
                "no_reservations": True,
                "no_unresolved_resources": True,
            },
        },
    }


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def test_policy_only_none_value_sentinel_certifies_as_fresh(self):
        root, _, _, params = self.fixture(kind="lora")
        params["value_selection"] = None
        result = certify_bundle(root, **params)
        bundle = validate_bundle({"path": result["path"], "sha256": result["sha256"]})
        self.assertEqual(bundle["value_selection"]["mode"], "fresh")

    def test_automatic_judge_request_can_select_the_original_protected_cut(self):
        from internal.elastic_run.native import _bind_checkpoint_judge_sharing
        from prime_rl.configs.trainer import DataLoaderConfig

        root, source, _, params = self.fixture("A", 40)
        source["trainer"]["data"] = DataLoaderConfig(judge_prefix_sharing=False).model_dump(mode="json")
        fingerprint = semantic_fingerprint(source, LEAVES)
        ref = certify_bundle(root, **{**params, "science_fingerprint": fingerprint})
        self.logical("A", {"A": self.row("A")})
        for requested in ("auto", True):
            data = DataLoaderConfig(judge_prefix_sharing=requested)
            _bind_checkpoint_judge_sharing(data, source, None)
            candidate = copy.deepcopy(source)
            candidate["trainer"]["data"] = data.model_dump(mode="json")
            candidate_hash = semantic_fingerprint(candidate, LEAVES)
            if requested == "auto":
                selected = select_bundle(
                    self.root, 40, target_steps=100, science_fingerprint=candidate_hash, source_proof_resolver=closed
                )
                assert selected["bundle_ref"]["sha256"] == ref["sha256"]
            else:
                assert candidate_hash != fingerprint
                with self.assertRaises(ValueError):
                    select_bundle(
                        self.root,
                        40,
                        target_steps=100,
                        science_fingerprint=candidate_hash,
                        source_proof_resolver=closed,
                    )

    def trainer_binding(self, trainer, publication, name):
        path = self.root / name
        atomic_json(path, {**read_json(trainer["manifest_path"]), "publication": publication})
        return {**trainer, "manifest_path": str(path), "sha256": sha256_file(path)}

    def test_saved_bundle_requires_its_own_policy_producer_at_the_same_cut(self):
        _, _, fingerprint, first = self.bundle("A", 40)
        _, _, _, sibling = self.bundle("A", 40, branch="A.b1")
        self.logical("A", {"A": self.row("A")})
        # Re-create previously saved bundles. All recorded digests verify, including the
        # trainer's binding. Both publications have the same run, attempt, term, generation and step.
        original, other = first["bundle"]["policy"], sibling["bundle"]["policy"]
        for policy, binding, reason in (
            (other, other, "another execution branch"),
            (original, {**original, "branch_id": "A.b1"}, "checkpoint does not bind"),
        ):
            mixed = copy.deepcopy(first["bundle"])
            mixed["policy"] = policy
            mixed["trainer"] = self.trainer_binding(mixed["trainer"], binding, "mixed-trainer.json")
            atomic_json(first["path"], mixed)
            with self.assertRaisesRegex(ValueError, reason):
                select_bundle(
                    self.root, 40, target_steps=100, science_fingerprint=fingerprint, source_proof_resolver=closed
                )

    def test_missing_certified_headers_allow_an_older_cut_but_never_a_fresh_restart(self):
        from internal.elastic_run.recovery import recovery_policy_cut

        _, _, fingerprint, older = self.bundle("A", 40)
        _, _, _, newest = self.bundle("A", 45)
        self.logical("A", {"A": self.row("A")})
        cut = {"target_steps": 100, "science_fingerprint": fingerprint, "branch_certified": True}
        Path(newest["path"]).unlink()
        assert recovery_policy_cut(self.root, "A", **cut)["bundle"]["step"] == 40
        Path(older["path"]).unlink()
        with pytest.raises(ValueError, match="certified.*missing"):
            recovery_policy_cut(self.root, "A", **cut)

    def artifact(self, root, files, identity):
        root.mkdir(parents=True)
        for name, data in files.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        manifest_path = root / "manifest.json"
        atomic_json(manifest_path, artifact_manifest(root, sorted(files), identity=identity), immutable=True)
        return {"path": str(root), "manifest_path": str(manifest_path), "sha256": sha256_file(manifest_path)}

    def fixture(
        self, attempt="A", step=40, *, kind="full", value=False, target=100, checkpoint_none=False, branch=None
    ):
        # branch: an in-attempt execution branch "<attempt>.b<n>" rooted under the attempt.
        root = self.root / "attempts" / attempt
        if branch is not None:
            root = root / "branches" / branch.rsplit(".b", 1)[1]
        identity = {"run_uid": "run", "attempt_uid": attempt, "term": 1, "generation": 0}
        policy_files = (
            {"model.safetensors": b"full weights"}
            if kind == "full"
            else {
                "adapter_model.safetensors": b"adapter weights",
                "adapter_config.json": b'{"base_model_name_or_path":"pinned/base"}',
            }
        )
        policy_identity = {**identity, "step": step, "kind": kind, "base_model": "pinned/base"}
        if branch is not None:
            policy_identity["branch_id"] = branch
        policy = self.artifact(root / "exports" / f"step_{step}", policy_files, policy_identity)
        policy.update(policy_identity)
        trainer_root = root / "checkpoints" / f"step_{step}" / "trainer"
        trainer_root.mkdir(parents=True)
        (trainer_root / ".metadata").write_bytes(b"DCP metadata")
        (trainer_root / "rank_0.distcp").write_bytes(b"optimizer/model/EMA bytes")
        inventory = INVENTORY if kind == "full" else []
        trainer_manifest = {
            "schema_version": 1,
            "identity": identity,
            "step": step,
            "next_step": step + 1,
            "dcp_subdir": ".",
            "inventory": inventory,
            "state_layouts": {entry["name"]: {"kind": "dict"} for entry in inventory},
            "publication": policy,
            "artifacts": artifact_manifest(
                trainer_root, [".metadata", "rank_0.distcp"], identity={**identity, "step": step}
            ),
        }
        trainer_path = trainer_root / "elastic_manifest.json"
        atomic_json(trainer_path, trainer_manifest, immutable=True)
        trainer = {"path": str(trainer_root), "manifest_path": str(trainer_path), "sha256": sha256_file(trainer_path)}
        orch = self.artifact(
            root / "canonical" / "orchestrator-cuts" / f"step_{step}",
            {"progress.pt": b"existing torch-encoded progress"},
            {**identity, "step": step, "shipped_step": step, "next_step": step + 1},
        )
        request = {
            "max_steps": target,
            "lr": 1e-6,
            "elastic_execution": True,
            "output_dir": str(root),
            "trainer": {
                "max_steps": target,
                "output_dir": str(root),
                "ckpt": None if checkpoint_none else {"resume_step": None, "output_dir": None, "interval": None},
            },
            "orchestrator": {
                "max_steps": target,
                "output_dir": str(root / "run_default"),
                "ckpt": None if checkpoint_none else {"resume_step": None, "interval": None},
                "client": {"base_url": ["http://old-pod/v1"]},
            },
            "env_vars": {"PRIME_ELASTIC_CONTEXT": str(root / "context.json")},
            "value_function": None,
        }
        selection = {"mode": "fresh", "enabled": False}
        if value:
            value_root = root / "value" / "checkpoints" / "step_17" / "trainer"
            reuse = value_root.exists()  # several bundles of one owner share its critic checkpoint
            value_root.mkdir(parents=True, exist_ok=True)
            (value_root / ".metadata").write_bytes(b"critic metadata")
            (value_root / "rank_0.distcp").write_bytes(b"critic optimizer/model")
            context = {
                **identity,
                "role": "value_trainer",
                "slot_uid": "value",
                "pod_uid": "value-pod",
                "incarnation": "value-process",
                "control_dir": str(root / "control"),
                "branch_id": attempt,
            }
            execution = ValueExecution(context, rank=0, barrier=lambda: None)
            execution.observed_update(84)
            if not reuse:
                execution.checkpoint(value_root, 17)
            manifest_path = value_root / "value_manifest.json"
            selection = {
                "mode": "checkpoint",
                "version": 17,
                "branch_id": attempt,
                "ref": {
                    "path": str(value_root),
                    "manifest_path": str(manifest_path),
                    "sha256": sha256_file(manifest_path),
                },
                "source_policy_lower_bound": 84,
            }
            request["value_function"] = {"output_dir": str(root / "value"), "ckpt": {"resume_step": None}, "lr": 1e-5}
        fingerprint = semantic_fingerprint(request, LEAVES)
        return (
            root,
            request,
            fingerprint,
            {
                "trainer_ref": trainer,
                "orchestrator_ref": orch,
                "policy_ref": policy,
                "science_fingerprint": fingerprint,
                "request": request,
                "value_selection": selection,
                "branch_id": branch or attempt,
                "expected_inventory": inventory,
                "execution_leaves": LEAVES,
            },
        )

    def bundle(self, *args, **kwargs):
        root, request, fingerprint, params = self.fixture(*args, **kwargs)
        return root, request, fingerprint, certify_bundle(root, **params)

    def logical(self, active, attempts):
        atomic_json(
            self.root / "logical-run.json",
            {"schema_version": 1, "run_uid": "run", "active_attempt": active, "attempts": attempts},
        )

    def row(self, attempt, *, parent=None, step=None):
        return {
            "root": f"attempts/{attempt}",
            "parent": parent,
            "branch_id": attempt,
            "resume_step": step,
            "parent_role_cuts": {}
            if parent is None
            else {
                "trainer": {"axis": "policy_update", "step": step},
                "orchestrator": {"axis": "shipping_step", "step": step},
            },
        }

    def consumer(self, new_root, *, missing_extra=False, mutate=None, defaults=None):
        def validate(stage, request, bundle):
            fixed = copy.deepcopy(request)
            fixed.pop("elastic_execution", None)
            fixed["env_vars"] = {}
            fixed["output_dir"] = fixed["trainer"]["output_dir"] = str(new_root)
            fixed["orchestrator"]["output_dir"] = str(new_root / "run_default")
            fixed["orchestrator"]["client"]["base_url"] = ["http://localhost:8000/v1"]
            for role in ("trainer", "orchestrator"):
                if fixed[role]["ckpt"] is None:
                    fixed[role]["ckpt"] = copy.deepcopy(defaults[role])
                fixed[role]["ckpt"]["resume_step"] = bundle["step"]
            if "output_dir" in fixed["trainer"]["ckpt"]:
                fixed["trainer"]["ckpt"]["output_dir"] = str(new_root)
            if isinstance(fixed.get("value_function"), dict):
                fixed["value_function"]["output_dir"] = str(new_root / "value")
                fixed["value_function"]["ckpt"]["resume_step"] = bundle["value_selection"].get("version")
            if mutate:
                mutate(stage, fixed)
            return {
                "validated": True,
                "full_state_verified": True,
                "managed_endpoints_rebound": True,
                "inventory": [] if missing_extra else bundle["trainer_inventory"],
                "request": fixed,
                "checkpoint_defaults": defaults or {},
            }

        return validate

    def test_full_and_lora_bundles_bind_exact_inventories(self):
        for kind in ("full", "lora"):
            with self.subTest(kind=kind):
                _, _, _, ref = self.bundle(kind, kind=kind)
                bundle = validate_bundle(ref)
                self.assertEqual(bundle["trainer_inventory"], INVENTORY if kind == "full" else [])
                self.assertEqual(len(read_json(bundle["policy"]["manifest_path"])["files"]), 1 if kind == "full" else 2)
                self.assertEqual(len(read_json(bundle["trainer"]["manifest_path"])["artifacts"]["files"]), 2)

    def test_missing_inventory_wrong_cut_and_changed_artifact_reject(self):
        root, _, _, params = self.fixture()
        wrong = {**params, "expected_inventory": []}
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            certify_bundle(root, **wrong)
        wrong = copy.deepcopy(params)
        wrong["policy_ref"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            certify_bundle(root, **wrong)
        _, _, _, other = self.fixture("other", step=41)
        with self.assertRaisesRegex(ValueError, "another run/attempt"):
            certify_bundle(root, **{**params, "orchestrator_ref": other["orchestrator_ref"]})
        (Path(params["trainer_ref"]["path"]) / "rank_0.distcp").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            certify_bundle(root, **params)
        self.assertFalse((root / "canonical" / "resume-bundles" / "step_40.json").exists())

    def test_latest_uses_effective_branch_and_never_superseded_suffix(self):
        self.bundle("A", 100)
        self.bundle("A", 40)
        _, _, fingerprint, _ = self.bundle("B", 50)
        self.logical("B", {"A": self.row("A"), "B": self.row("B", parent="A", step=40)})
        selected = select_bundle(
            self.root, target_steps=100, science_fingerprint=fingerprint, source_proof_resolver=closed
        )
        self.assertEqual((selected["source_attempt"], selected["bundle"]["step"]), ("B", 50))
        with self.assertRaisesRegex(ValueError, "No complete eligible"):
            select_bundle(
                self.root, 100, target_steps=100, science_fingerprint=fingerprint, source_proof_resolver=closed
            )

    def test_noop_at_target_and_no_implicit_extension(self):
        _, _, fingerprint, _ = self.bundle(step=100)
        self.logical("A", {"A": self.row("A")})
        selected = select_bundle(
            self.root, target_steps=100, science_fingerprint=fingerprint, source_proof_resolver=None
        )
        self.assertEqual(selected["disposition"], "ALREADY_AT_TARGET")
        with self.assertRaisesRegex(ValueError, "Changing the frozen"):
            select_bundle(self.root, target_steps=101, science_fingerprint=fingerprint, source_proof_resolver=closed)

    def test_resume_requires_every_source_to_be_released_not_merely_absent(self):
        _, _, fingerprint, _ = self.bundle()
        self.logical("A", {"A": self.row("A")})
        with self.assertRaisesRegex(ValueError, "resolver is required"):
            select_bundle(self.root, target_steps=100, science_fingerprint=fingerprint, source_proof_resolver=None)

        def live(run, attempt):
            proof = closed(run, attempt)
            proof["cleanup"]["proof"]["no_live_processes"] = False
            return proof

        with self.assertRaisesRegex(ValueError, "not proved"):
            select_bundle(self.root, target_steps=100, science_fingerprint=fingerprint, source_proof_resolver=live)

    def test_explicit_ahead_critic_retains_unknown_token_provenance(self):
        _, _, _, ref = self.bundle(value=True)
        selection = validate_bundle(ref)["value_selection"]
        self.assertEqual(
            (selection["version"], selection["source_policy_lower_bound"], selection["source_policy_bounds"]),
            (17, 84, "unknown"),
        )
        self.assertIn("44 policy versions ahead", selection["provenance"])

    def test_explicit_fresh_critic_does_not_require_collected_historical_critic(self):
        _, request, fingerprint, ref = self.bundle(value=True)
        old = Path(ref["bundle"]["value_selection"]["ref"]["path"]) / "rank_0.distcp"
        old.unlink()
        self.logical("A", {"A": self.row("A")})
        selected = select_bundle(
            self.root,
            target_steps=100,
            science_fingerprint=fingerprint,
            source_proof_resolver=closed,
            value_selection={"mode": "fresh"},
        )
        self.assertEqual(selected["bundle"]["value_selection"]["mode"], "fresh")
        destination = self.root / "fresh-critic-export"
        result = export_fixed(
            ref,
            destination,
            request,
            self.consumer(destination),
            source_proof_resolver=closed,
            value_selection={"mode": "fresh"},
        )
        fixed = read_json(result["request_path"])
        self.assertIsNone(fixed["value_function"]["ckpt"]["resume_step"])
        self.assertFalse((destination / "value/checkpoints").exists())

    def test_latest_reports_invalid_newer_bundle_and_selects_last_complete(self):
        self.bundle("A", 40)
        _, _, fingerprint, newer = self.bundle("A", 50)
        (Path(newer["bundle"]["trainer"]["path"]) / "rank_0.distcp").write_bytes(b"corrupt newer save")
        self.logical("A", {"A": self.row("A")})
        selected = select_bundle(
            self.root, target_steps=100, science_fingerprint=fingerprint, source_proof_resolver=closed
        )
        self.assertEqual((selected["bundle"]["step"], selected["rollback_after_step"]), (40, 40))
        self.assertEqual([row["step"] for row in selected["rejected_candidates"]], [50])
        with self.assertRaises(ValueError):
            select_bundle(
                self.root, 50, target_steps=100, science_fingerprint=fingerprint, source_proof_resolver=closed
            )

    def test_unstable_newest_bundle_does_not_select_an_older_cut(self):
        from internal.elastic_run import verified

        self.bundle("A", 40)
        _, _, fingerprint, newer = self.bundle("A", 50)
        self.logical("A", {"A": self.row("A")})
        inode = (Path(newer["bundle"]["policy"]["path"]) / "model.safetensors").stat().st_ino
        check, passes = verified.check_hash_snapshot, 0

        def churning(before, after, current):
            nonlocal passes
            if current.st_ino == inode:
                passes += 1
                current = os.stat_result(
                    tuple(current), {"st_mtime_ns": current.st_mtime_ns, "st_ctime_ns": before.st_ctime_ns + 1}
                )
            return check(before, after, current)

        args = dict(target_steps=100, science_fingerprint=fingerprint, source_proof_resolver=closed)
        with (
            patch.object(verified, "MEMO", verified.VerificationMemo()),
            patch.object(verified, "check_hash_snapshot", churning),
        ):
            for selector in (-1, 50):
                with self.subTest(selector=selector), self.assertRaises(BlockingIOError) as unstable:
                    select_bundle(self.root, selector, **args)
                assert verified.transient_storage_error(unstable.exception)
            assert passes == 4  # two complete attempts per selector
        assert select_bundle(self.root, -1, **args)["bundle"]["step"] == 50

    def test_latest_skips_damaged_bundle_contents_but_explicit_selector_rejects(self):
        _, _, _, older = self.bundle("A", 40)
        _, _, fingerprint, newer = self.bundle("A", 50)
        header = read_json(newer["path"])
        required = (
            "schema_version",
            "run_uid",
            "attempt_uid",
            "branch_id",
            "step",
            "next_step",
            "attempt_root",
            "request",
            "trainer",
            "policy",
            "orchestrator",
            "trainer_inventory",
            "target_steps",
            "science_fingerprint",
        )
        damages = {f"missing {key}": {k: v for k, v in header.items() if k != key} for key in required}
        damages.update(
            truncated=None,
            redirect={**damages["missing trainer"], "path": older["path"], "sha256": older["sha256"]},
            null_request={**header, "request": None},
            null_leaves={**header, "execution_leaves": None},
            malformed_leaf={**header, "execution_leaves": [42]},
            malformed_target={**header, "target_steps": False},
        )
        self.logical("A", {"A": self.row("A")})
        options = {"target_steps": 100, "science_fingerprint": fingerprint, "source_proof_resolver": closed}
        for name, damaged in damages.items():
            with self.subTest(damaged=name):
                if damaged is None:
                    Path(newer["path"]).write_bytes(b'{"schema_version":1,')
                else:
                    atomic_json(newer["path"], damaged)
                selected = select_bundle(self.root, **options)
                self.assertEqual(selected["bundle"]["step"], 40)
                self.assertEqual([row["step"] for row in selected["rejected_candidates"]], [50])
                with self.assertRaises(ValueError):
                    select_bundle(self.root, 50, **options)

    def test_latest_skips_every_unreadable_header_and_reports_why_when_none_remain(self):
        _, _, fingerprint, first = self.bundle("A", 40)
        _, _, _, second = self.bundle("A", 50)
        self.logical("A", {"A": self.row("A")})
        Path(second["path"]).write_bytes(b'{"schema_version":1,')
        Path(first["path"]).write_bytes(b'{"schema_version": 1, "schema_version": 1')
        with self.assertRaisesRegex(ValueError, r"2 rejected: step 50: .*; step 40: "):
            select_bundle(self.root, target_steps=100, science_fingerprint=fingerprint, source_proof_resolver=closed)

    def test_export_copies_existing_encoding_and_preserves_source_and_critic_selector(self):
        for kind in ("full", "lora"):
            with self.subTest(kind=kind):
                _, request, _, ref = self.bundle(kind, kind=kind, value=True)
                before = sha256_file(ref["bundle"]["trainer"]["manifest_path"])
                destination = self.root / f"fixed-{kind}"
                result = export_fixed(
                    ref, destination, request, self.consumer(destination), source_proof_resolver=closed
                )
                exported = read_json(result["request_path"])
                self.assertEqual(exported["value_function"]["ckpt"]["resume_step"], 17)
                self.assertEqual(read_json(destination / "value/checkpoints/step_17/STABLE"), {"step": 17})
                self.assertEqual(
                    (destination / "value/checkpoints/step_17/trainer/rank_0.distcp").read_bytes(),
                    b"critic optimizer/model",
                )
                self.assertEqual(sha256_file(ref["bundle"]["trainer"]["manifest_path"]), before)
                self.assertNotEqual(result["metrics_uid"], ref["bundle"]["attempt_uid"])
                self.assertEqual(
                    (destination / "checkpoints/step_40/trainer/rank_0.distcp").read_bytes(),
                    b"optimizer/model/EMA bytes",
                )

    def test_export_payloads_are_fsynced_before_consumer_validation(self):
        _, request, _, ref = self.bundle("A", value=True)
        destination = self.root / "durable-export"
        synced = set()
        fsync = os.fsync

        def observe(descriptor):
            info = os.fstat(descriptor)
            synced.add((info.st_dev, info.st_ino))
            fsync(descriptor)

        def check(stage, fixed):
            for relative in (
                "checkpoints/step_40/trainer/rank_0.distcp",
                "run_default/checkpoints/step_40/orchestrator/progress.pt",
                "value/checkpoints/step_17/trainer/rank_0.distcp",
            ):
                info = (stage / relative).stat()
                self.assertIn((info.st_dev, info.st_ino), synced)

        with patch("os.fsync", side_effect=observe):
            export_fixed(
                ref,
                destination,
                request,
                self.consumer(destination, mutate=check),
                source_proof_resolver=closed,
            )

    def test_export_requires_independent_foreign_critic_owner_release(self):
        _, request, _, policy = self.bundle("policy", value=True)
        _, _, _, critic = self.bundle("critic", value=True)
        selection = validate_bundle(critic)["value_selection"]
        calls = []

        def one_owner_live(run, attempt):
            calls.append(attempt)
            proof = closed(run, attempt)
            if attempt == "critic":
                proof["cleanup"]["proof"]["no_live_processes"] = False
            return proof

        destination = self.root / "fixed-foreign-critic"
        with self.assertRaisesRegex(ValueError, "not proved"):
            export_fixed(
                policy,
                destination,
                request,
                self.consumer(destination),
                source_proof_resolver=one_owner_live,
                value_selection=selection,
            )
        self.assertIn("critic", calls)
        self.assertFalse(destination.exists())

    def test_partial_or_unapproved_consumer_leaves_no_destination(self):
        _, request, _, ref = self.bundle()
        destination = self.root / "failed-export"
        for consumer in (
            self.consumer(destination, missing_extra=True),
            self.consumer(destination, mutate=lambda _, cfg: cfg.update(lr=9e-4)),
        ):
            with self.assertRaises(ValueError):
                export_fixed(ref, destination, request, consumer, source_proof_resolver=closed)
            self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(".failed-export.export-*")), [])

    def test_consumer_cannot_modify_copied_checkpoint_bytes(self):
        _, request, _, ref = self.bundle()
        destination = self.root / "mutated-copy"

        def mutate(stage, cfg):
            (stage / "checkpoints/step_40/trainer/rank_0.distcp").write_bytes(b"changed by consumer")

        with self.assertRaisesRegex(ValueError, "mismatch"):
            export_fixed(
                ref, destination, request, self.consumer(destination, mutate=mutate), source_proof_resolver=closed
            )
        self.assertFalse(destination.exists())
        self.assertEqual(
            (Path(ref["bundle"]["trainer"]["path"]) / "rank_0.distcp").read_bytes(), b"optimizer/model/EMA bytes"
        )

    def test_existing_or_raced_destination_is_not_overwritten(self):
        _, request, _, ref = self.bundle()
        destination = self.root / "raced"

        def race(_, cfg):
            destination.mkdir()
            (destination / "other-owner.txt").write_text("preserve")

        with self.assertRaises(FileExistsError):
            export_fixed(
                ref, destination, request, self.consumer(destination, mutate=race), source_proof_resolver=closed
            )
        self.assertEqual((destination / "other-owner.txt").read_text(), "preserve")

    def test_at_target_export_has_no_runnable_resume_request(self):
        _, request, _, ref = self.bundle(step=100)
        destination = self.root / "final-artifact"
        result = export_fixed(ref, destination, request, self.consumer(destination), source_proof_resolver=closed)
        self.assertEqual((result["disposition"], result["request_path"]), ("ARTIFACT_ONLY_AT_TARGET", None))
        self.assertFalse((destination / "request.json").exists())

    def test_forced_off_checkpoint_container_normalizes_only_pinned_defaults(self):
        _, request, _, ref = self.bundle(checkpoint_none=True)
        defaults = {
            "trainer": {
                "interval": None,
                "resume_step": None,
                "output_dir": None,
                "skip_optimizer": False,
                "skip_scheduler": False,
                "skip_progress": False,
                "future_owner_field": "unchanged",
            },
            "orchestrator": {"interval": None, "resume_step": None},
        }
        destination = self.root / "forced-off-export"
        result = export_fixed(
            ref, destination, request, self.consumer(destination, defaults=defaults), source_proof_resolver=closed
        )
        self.assertEqual(read_json(result["request_path"])["trainer"]["ckpt"]["interval"], None)
        rejected = self.root / "future-retune"
        with self.assertRaisesRegex(ValueError, "outside normal full-state"):
            export_fixed(
                ref,
                rejected,
                request,
                self.consumer(
                    rejected,
                    defaults=defaults,
                    mutate=lambda _, cfg: cfg["trainer"]["ckpt"].update(future_owner_field="changed"),
                ),
                source_proof_resolver=closed,
            )
        self.assertFalse(rejected.exists())


if __name__ == "__main__":
    unittest.main()


def test_restore_inputs_bind_exactly_the_selected_cut_and_frozen_critic():
    from internal.elastic_run.recovery import restore_inputs

    assert restore_inputs(None, {"mode": "fresh"}, initial_policy={"path": "/base"}) == (
        {"initial_policy": {"path": "/base"}},
        {},
    )
    resume = {
        "bundle_ref": {"path": "/b/step_40.json", "sha256": "b" * 64},
        "bundle": {
            "trainer": {"path": "/ckpt/40"},
            "policy": {"path": "/pub/40", "sha256": "p" * 64},
            "orchestrator": {"path": "/cut/40", "sha256": "o" * 64},
        },
    }
    record, paths = restore_inputs(resume, {"mode": "fresh"}, initial_policy={"path": "/base"})
    assert record == {
        "initial_policy": {"path": "/pub/40", "sha256": "p" * 64},
        "resume_checkpoint": "/ckpt/40",
        "parent_bundle": resume["bundle_ref"],
    }
    assert paths == {"orchestrator_resume_checkpoint": "/cut/40", "orchestrator_resume_manifest_sha256": "o" * 64}
    critic = {"mode": "checkpoint", "version": 17, "ref": {"path": "/value/17", "sha256": "v" * 64}}
    _, paths = restore_inputs(resume, critic, initial_policy=None)
    assert (paths["value_resume_checkpoint"], paths["value_manifest_sha256"], paths["value_resume_version"]) == (
        "/value/17",
        "v" * 64,
        17,
    )
    # A recovery before the first policy bundle still restores its frozen critic.
    record, paths = restore_inputs(None, critic, initial_policy={"path": "/base"})
    assert record == {"initial_policy": {"path": "/base"}}
    assert paths == {
        "value_resume_checkpoint": "/value/17",
        "value_manifest_sha256": "v" * 64,
        "value_resume_version": 17,
    }


def test_recovery_policy_cut_is_none_before_any_bundle_and_refuses_at_target():
    from internal.elastic_run.recovery import recovery_policy_cut

    case = RecoveryTests("setUp")
    case.setUp()
    try:
        _, _, fingerprint, _ = case.fixture("A", 40)  # artifacts exist, nothing certified
        case.logical("A", {"A": case.row("A")})
        assert recovery_policy_cut(case.root, "A", target_steps=100, science_fingerprint=fingerprint) is None
        case.bundle("A", 50, target=50)
        _, _, at_target, _ = case.fixture("A", 51, target=50)
        with pytest.raises(ValueError, match="frozen training target"):
            recovery_policy_cut(case.root, "A", target_steps=50, science_fingerprint=at_target)
    finally:
        case.temporary.cleanup()
