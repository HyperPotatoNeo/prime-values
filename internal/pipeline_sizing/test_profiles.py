import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from profiles import ProfileError, from_toml

# Material subset of the generated November 27 proposer-first MaxRL production config;
# run names, paths and endpoints are placeholders.
BASE = """\
seq_len = 131072
output_dir = "maxrl"
elastic_execution = true
max_steps = 400

[model]
name = "Qwen/Qwen3.5-4B"

[trainer.model]
impl = "hf"
optim_cpu_offload = false
dp_replicate = 2
optimization_dtype = "float32"
cp = 1
ep = 1

[trainer.optim]
lr = 1e-06

[wandb]
name = "run-maxrl-trainer"

[inference]
seed = 42
gpu_memory_utilization = 0.85

[inference.model]
max_model_len = 262144

[inference.vllm_extra]
max_num_seqs = 64

[inference.parallel]
tp = 1

[orchestrator]
batch_size = 512
group_size = 8
max_inflight_rollouts = 768
max_off_policy_steps = 3

[orchestrator.renderer]
name = "qwen3.5"
enable_thinking = true

[orchestrator.algo]
type = "duel_rl"
advantage_mode = "max_rl"

[orchestrator.train.sampling]
max_completion_tokens = 49152

[[orchestrator.train.env]]
name = "nemotron_duel_rl"

[orchestrator.train.env.env]
id = "nemotron_duel_rl"

[orchestrator.train.env.env.agent]
harness = {id="nemotron_duel_rl"}
runtime = {type="subprocess"}

[orchestrator.train.env.env.taskset]
id = "nemotron_duel_buckets"
dataset_path = "/data/run/train.jsonl"
membership_path = "/data/run/members.json"
membership_sha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
seed = 42

[orchestrator.train.env.env.taskset.task]
group_size = 8
model_snapshot = "/data/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
journal_dir = "/data/run/judges/maxrl"
judge_profile = "proof_review"
qwen_url = "http://judge.invalid:8100/v1"
qwen_output_tokens = 32768
model_revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
qwen_model = "Qwen/Qwen3.5-4B"
reward_judge = "qwen"
sol_mode = "batch_only"
judge_concurrency = 32

[orchestrator.train.env.env.taskset.task.duel_rl]
protocol = "proposer_first_duel"
proposer_turns = 1
adversary_turns = 1
ally_turns = 1
history_mode = "visible_only"
proposer_budget = 49152
adversary_budget = 32768
ally_budget = 32768
inference_context = 262144
trainer_context = 131072
judge_output_tokens = 32768
sol_output_tokens = 65536

[orchestrator.model.client.headers]
Connection = "close"

[deployment]
type = "multi_node"
gpus_per_node = 8
num_train_nodes = 2
num_infer_nodes = 1
num_infer_replicas = 6
nodes_per_fsdp_group = 1
"""
SHORT_16K = [  # the November 28 16K/8K-judge variant on 3 trainer / 5 inference nodes
    ("adversary_budget = 32768", "adversary_budget = 16384"), ("ally_budget = 32768", "ally_budget = 16384"),
    ("qwen_output_tokens = 32768", "qwen_output_tokens = 8192"), ("judge_output_tokens = 32768", "judge_output_tokens = 8192"),
    ("num_train_nodes = 2", "num_train_nodes = 3"), ("dp_replicate = 2", "dp_replicate = 3"),
    ("num_infer_replicas = 6", "num_infer_replicas = 5"), ("judges/maxrl", "judges/maxrl-16k-seed42"),
]  # fmt: skip


try:
    from prime_rl.configs.rl import RLConfig
except ImportError:
    RLConfig = None


@unittest.skipUnless(RLConfig, "Authored configs need the prepared Prime Values Python")
class ProfileTests(unittest.TestCase):
    def load(self, *edits, hardware="8xH200"):
        text = BASE
        for old, new in edits:
            self.assertIn(old, text)
            text = text.replace(old, new, 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.toml"
            path.write_text(text)
            return from_toml(path, hardware=hardware)

    def test_production_maxrl(self):
        profile = self.load()
        self.assertRegex(profile.pop("workload_variant"), r"^[0-9a-f]{16}$")
        self.assertRegex(profile.pop("layout"), r"^8gpu-nodes;train=fsdp1n,cp1;infer=1n,tp1;cfg=[0-9a-f]{12}$")
        roles = [
            dict(name=n, calls=1, output_tokens=t)
            for n, t in (("proposer", 49152), ("adversary", 32768), ("ally", 32768))
        ]
        self.assertEqual(profile, dict(
            model="Qwen3.5-4B", backend="vllm", hardware="8xH200", family="nemotron-proposer-first",
            reward_path="qwen-judge:Qwen3.5-4B:proof_review:sol-batch_only", batch_size=512, group_size=8,
            quota=768, trainer_context=131072, inference_context=262144, judge_context=262144, trainer_unit=1, inference_unit=1, roles=roles,
            judge_output_tokens=32768, objective="max_rl"))  # fmt: skip

    def test_scaling_arm_and_run_identity_changes_stay_comparable(self):
        base = self.load()
        variants = {
            "centered": [('"max_rl"', '"centered"')],
            "16k": SHORT_16K,
            "24k": [("adversary_budget = 32768", "adversary_budget = 24576"), ("ally_budget = 32768", "ally_budget = 24576")],
            "serial": [("adversary_turns = 1", "adversary_turns = 2")],
            "shape": [("batch_size = 512", "batch_size = 256"), ("max_inflight_rollouts = 768", "max_inflight_rollouts = 384")],
            "run identity": [('"maxrl"', '"grpo-seed43"'), ("seed = 42", "seed = 43"), ("judge.invalid", "judge2.invalid"),
                             ('"run-maxrl-trainer"', '"run-grpo-trainer"'), ("/data/run/", "/data/run2/")],
            "legacy spelling": [('"proposer_first_duel"', '"proposer_first_debate"')],
            "credential": [("[orchestrator.model.client.headers]", '[orchestrator.model.client]\napi_key_var = "SECRET_ENV_NAME"\n\n'
                                                                   "[orchestrator.model.client.headers]")],
        }  # fmt: skip
        for name, edits in variants.items():
            with self.subTest(name):
                profile = self.load(*edits)
                self.assertEqual(profile["layout"], base["layout"])
                self.assertNotIn("SECRET_ENV_NAME", json.dumps(profile))
        self.assertEqual(self.load(('"max_rl"', '"centered"'))["objective"], "grpo")
        short = self.load(*SHORT_16K)
        self.assertEqual(
            ([r["output_tokens"] for r in short["roles"]], short["judge_output_tokens"]), ([49152, 16384, 16384], 8192)
        )
        serial = self.load(("adversary_turns = 1", "adversary_turns = 2"))
        self.assertEqual([r["name"] for r in serial["roles"]], ["proposer", "adversary", "ally", "adversary"])

    def test_units_are_node_increments(self):
        wide = self.load(
            ("num_train_nodes = 2", "num_train_nodes = 4"), ("nodes_per_fsdp_group = 1", "nodes_per_fsdp_group = 2")
        )
        self.assertEqual((wide["trainer_unit"], wide["inference_unit"]), (2, 1))
        self.assertIn("train=fsdp2n", wide["layout"])
        self.assertNotEqual(wide["layout"], self.load()["layout"])

    def test_changed_data_and_learning_rate_transfer_as_distinct_variants(self):
        base = self.load()
        for edit in [('"bbbbbbbb', '"0000bbbb'), ("lr = 1e-06", "lr = 2e-06")]:
            changed = self.load(edit)
            self.assertEqual(changed["layout"], base["layout"])
            self.assertNotEqual(changed["workload_variant"], base["workload_variant"])

    def test_science_and_execution_changes_separate_layouts(self):
        base = self.load()["layout"]
        for edit in [
            ('"visible_only"', '"full"'), ('judge_profile = "proof_review"', 'judge_profile = "legacy"'),
            ('qwen_model = "Qwen/Qwen3.5-4B"', 'qwen_model = "Qwen/Qwen3.5-9B"'), ('reward_judge = "qwen"', 'reward_judge = "qwen"\nsol_reward_probability = 0.5'),
            ('"batch_only"', '"sync"'), ("snapshots/851bf6e8", "snapshots/000bf6e8"),
            ("[deployment]", "[ckpt]\ninterval = 1\n\n[deployment]"),
            ("max_model_len = 262144", 'max_model_len = 262144\ndtype = "bfloat16"'),
            ("max_num_seqs = 64", "max_num_seqs = 128"), ("tp = 1", "tp = 2"),
            ("max_off_policy_steps = 3", "max_off_policy_steps = 8"), ('"float32"', '"bfloat16"'),
            ("[deployment]", '[[orchestrator.pre_batch_filters]]\ntype = "gibberish"\n\n[deployment]'),
        ]:  # fmt: skip
            with self.subTest(edit[1]):
                self.assertNotEqual(self.load(edit)["layout"], base)

    def test_unsupported_configs_point_to_profile(self):
        cases = {
            "legacy protocol": [('"proposer_first_duel"', '"proposer_adversary_duel"')],
            "count-only legacy protocol": [('protocol = "proposer_first_duel"\n', ""), ("ally_turns = 1\n", "")],
            "bad schedule": [("adversary_turns = 1", "adversary_turns = 3")],
            "tp across nodes": [("tp = 1", "tp = 16")],
            "partial fsdp group": [("nodes_per_fsdp_group = 1", "nodes_per_fsdp_group = 3")],
            "mismatched sampling": [("max_completion_tokens = 49152", "max_completion_tokens = 17")],
            "mixed envs": [("[deployment]", '[[orchestrator.train.env]]\nname = "other"\n\n[deployment]')],
            "deprecated alias": [("max_off_policy_steps = 3", "max_off_policy_steps = 3\nrollouts_per_example = 8")],
            "non-native env": [('id = "nemotron_duel_rl"', 'id = "other_env"')],
            "group mismatch": [("group_size = 8\nmodel_snapshot", "group_size = 4\nmodel_snapshot")],
            "other objective": [('"max_rl"', '"ppo"')],
            "single node": [('type = "multi_node"', 'type = "single_node"')],
        }
        for name, edits in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ProfileError, "--profile"):
                self.load(*edits)
        for hardware in ("H200", "4xH200", " "):
            with self.subTest(hardware), self.assertRaisesRegex(ProfileError, "--hardware"):
                self.load(hardware=hardware)

    def test_bundled_and_overlaid_configs_match_the_resolved_native_workload(self):
        try:
            from prime_rl.configs.rl import RLConfig
        except ImportError:
            self.skipTest("The authored config projection requires the Prime Values config environment")
        from profiles import from_config, read_config

        recipe = Path(__file__).resolve().parents[2] / "tasks/nemotron/configs/duel.toml"
        raw = read_config([recipe])
        raw["orchestrator"]["algo"] = {"type": "duel_rl", "advantage_mode": "max_rl"}
        raw["orchestrator"]["group_size"] = 2
        raw["orchestrator"]["train"]["env"][0]["group_size"] = 8
        cfg = RLConfig.model_validate(raw)
        env = cfg.orchestrator.train.env[0]
        settings = env.env.taskset.task.duel_rl
        projected = from_config(raw, hardware="8xH200")
        self.assertEqual(projected["objective"], "grpo")
        self.assertEqual(
            (projected["group_size"], projected["trainer_context"]), (env.group_size, cfg.trainer.model.seq_len)
        )
        self.assertEqual(
            [r["output_tokens"] for r in projected["roles"]], [settings.budget(role) for role in settings.roles]
        )
        raw = read_config([recipe, recipe.with_name("value.toml")])
        critic = from_config(raw, hardware="8xH200")
        raw["value_function"]["batch_size"] *= 2
        self.assertNotEqual(critic["layout"], from_config(raw, hardware="8xH200")["layout"])

    def test_external_critic_needs_measured_capacity(self):
        from copy import deepcopy

        from profiles import resolve_config

        raw = tomllib.loads(BASE)
        self.assertEqual(resolve_config(raw, hardware="8xH200").value_nodes, 0)
        raw["orchestrator"]["value_function"] = {
            "warmup_updates": 17,
            "evaluator": {"base_url": ["http://external-critic:29612"]},
        }
        native = RLConfig.model_validate(deepcopy(raw))
        self.assertIsNone(native.value_function)
        self.assertEqual(native.orchestrator.value_function.warmup_updates, 17)
        with self.assertRaisesRegex(ProfileError, r"external orchestrator.value_function.*--profile"):
            resolve_config(raw, hardware="8xH200")

    def test_native_defaults_and_overrides_select_the_same_workload(self):
        base = self.load()
        for edits in (
            [('protocol = "proposer_first_duel"\n', "")],
            [('advantage_mode = "max_rl"', 'advantage_mode = "max_rl"\nbaseline = {type = "mean"}')],
            [("dp_replicate = 2", "dp_replicate = 3")],  # deployment explicitly sets two islands
            [("judge_output_tokens = 32768", "judge_output_tokens = 32768\njudge_reservation_factor = 1.25")],
            [("judge_output_tokens = 32768", "judge_output_tokens = 32768\nqwen_context = 262144")],
        ):
            with self.subTest(edits):
                self.assertEqual(self.load(*edits), base)

    def test_active_sol_cost_and_dataset_source(self):
        sync = ('"batch_only"', '"sync"')
        baseline = self.load(sync)
        changed = self.load(sync, ("sol_output_tokens = 65536", "sol_output_tokens = 8192"))
        self.assertNotEqual(changed["layout"], baseline["layout"])
        on_disk = self.load(("[deployment]", '[weight_broadcast]\ntype = "filesystem"\n\n[deployment]'))
        self.assertNotEqual(on_disk["layout"], self.load()["layout"])
        moved = self.load(sync, ("train.jsonl", "other.jsonl"))
        self.assertNotEqual(moved["workload_variant"], baseline["workload_variant"])

    def test_unknown_geometry(self):
        automatic = [("dp_replicate = 2\n", ""), ("nodes_per_fsdp_group = 1\n", "")]
        with self.assertRaisesRegex(ProfileError, "multi-node"):
            self.load(*automatic)
        single = self.load(*automatic, ("num_train_nodes = 2", "num_train_nodes = 1"))
        self.assertTrue(single["layout"].startswith("unverified-auto-mesh;"))
        self.assertEqual(single["trainer_unit"], 1)
        with self.assertRaisesRegex(ProfileError, "expert parallelism"):
            self.load(("ep = 1", 'ep = "auto"'))


class ArchiveTests(unittest.TestCase):
    def test_unrecorded_config_without_native_environment(self):
        from profiles import from_config

        with patch.dict(sys.modules, {"prime_rl.configs.rl": None}):
            with self.assertRaisesRegex(ProfileError, "prepared Prime Values Python"):
                from_config(tomllib.loads(BASE), hardware="8xH200")

    def test_shared_sparse_charges_expected_serial_draws_to_policy(self):
        from nemotron_duel_rl.make_config import candidate
        from profiles import from_config
        from recommendation import _topology

        raw = candidate(
            "/policy",
            "/data",
            "/journals",
            "/out",
            shared_judge={"mode": "sparse_rl"},
            sol_reward_probability=0.1,
            judge_loss_weight=0.25,
        )
        raw["trainer"]["model"]["ep"] = 1
        actual = from_config(raw, hardware="8xH200")
        self.assertTrue(actual["reward_path"].startswith("shared-policy:sparse_rl"))
        self.assertEqual(actual["judge_credit_rule_version"], 2)
        self.assertAlmostEqual(actual["roles"][-1]["serial_draws"], 1.7)
        self.assertEqual(actual["roles"][-1]["name"], "judge")
        work, depth, stages, *_ = _topology(actual)
        self.assertAlmostEqual(
            work, sum(r["output_tokens"] for r in actual["roles"][:-1]) + 1.7 * actual["roles"][-1]["output_tokens"]
        )
        self.assertEqual(depth, work)
        self.assertAlmostEqual(stages, 4.7)


if __name__ == "__main__":
    unittest.main()
