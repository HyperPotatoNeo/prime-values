"""Offline full-capacity split planning and warm-window recording."""

import argparse
import json
import sys
from pathlib import Path

from feedback import capture, gpus_per_node, load_studies, save_record
from profiles import UNVERIFIED_MESH, read_config, resolve_config
from recommendation import recommend, validate_profile

HERE = Path(__file__).resolve().parent


def catalog_evidence(catalog):
    """Only expressly matched, same-budget arms are comparative evidence."""
    profiles = catalog["starting_profiles"]
    blocks = {}
    for row in catalog["observations"]:
        if "comparison" not in row:
            continue
        profile = profiles[row["starting_profile"]]
        block = blocks.setdefault(
            row["comparison"],
            dict(
                study_id=row["comparison"], evidence=row["evidence"], profile=profile, service_nodes=0, measurements=[]
            ),
        )
        if profile != block["profile"] or block["evidence"].split("#")[0] != row["evidence"].split("#")[0]:
            raise ValueError(f"Inconsistent archived comparison {row['comparison']}")
        measurement = {k: row[k] for k in ("trainer_nodes", "inference_nodes", "updates", "seconds")}
        if "judge_exposure" in row:
            measurement["judge_exposure"] = row["judge_exposure"]
        block["measurements"].append(measurement)

    priors = []
    for ref in catalog["workload_references"]:
        if "starting_profile" in ref:
            target = ref["provisional_recommended_full_target"]
            width = gpus_per_node(profiles[ref["starting_profile"]])
            if not width or any(target[key] % width for key in ("judge_gpus", "trainer_gpus", "inference_gpus")):
                raise ValueError(f"Prior {ref['workload']} needs whole nodes of its declared hardware class")
            priors.append(
                dict(
                    profile=profiles[ref["starting_profile"]],
                    service_nodes=target["judge_gpus"] // width,
                    trainer_nodes=target["trainer_gpus"] // width,
                    inference_nodes=target["inference_gpus"] // width,
                    evidence=ref["policy_pause_window"]["evidence"],
                )
            )
    return list(blocks.values()), priors


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog=f"{Path(sys.argv[0]).name} {sys.argv[1]}")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, action="append", help="Run TOML; repeat for overlays in launch order")
    source.add_argument("--profile", type=Path, help="Workload features as JSON")
    source.add_argument("--known-profile", help="Named starting profile in the calibration catalog")
    parser.add_argument("--hardware", help="Actual node class, for example 8xH200 (required with --config)")
    parser.add_argument("--execution-cohort", help="Separate evidence after a material engine or trainer change")
    parser.add_argument("--catalog", type=Path, default=HERE / "calibration.json")
    parser.add_argument(
        "--feedback-dir",
        type=Path,
        default=HERE / "feedback",
        help="Directory of recorded warm windows (default: published feedback beside the catalog tool)",
    )
    parser.add_argument(
        "--service-nodes", type=int, required=True, help="All dedicated GPU service nodes, including judges"
    )
    recording = sys.argv[1] == "record"
    if recording:
        parser.add_argument("--trace", type=Path, required=True, help="Canonical trainer incarnation JSONL")
        parser.add_argument(
            "--judge-credit-rule-version", type=int, help="Deployed sparse-judge rule from the run journal"
        )
        parser.add_argument("--replicate", help="Independent seed or draw cohort, shared across its arms")
        parser.add_argument("--block", required=True, help="Stable matched comparison ID, common to all its arms")
        parser.add_argument("--evidence", required=True, help="Durable source/placement receipt")
        parser.add_argument("--trainer-nodes", type=int, required=True, help="Admitted trainer nodes during the window")
        parser.add_argument("--inference-nodes", type=int, required=True, help="Admitted policy inference nodes")
        parser.add_argument("--first-step", type=int, required=True, help="First warm completed boundary")
        parser.add_argument("--last-step", type=int, required=True, help="Last warm completed boundary")
    else:
        parser.add_argument("--max-nodes", type=int, required=True, help="Total full-target budget including services")
    args = parser.parse_args(sys.argv[2:])
    try:
        catalog = json.loads(args.catalog.read_text())
        if args.config:
            if not args.hardware:
                parser.error("--config requires --hardware")
            workload = resolve_config(read_config(args.config), hardware=args.hardware)
            profile = workload.profile
            if args.service_nodes < workload.value_nodes + profile.get("ema_nodes", 0):
                parser.error("--service-nodes must include all dedicated value and EMA nodes")
        elif args.profile:
            profile = json.loads(args.profile.read_text())
        else:
            profiles = catalog["starting_profiles"]
            if args.known_profile not in profiles:
                parser.error(
                    f"Unknown profile {args.known_profile!r}. Available profiles: {', '.join(sorted(profiles))}"
                )
            profile = profiles[args.known_profile]
        validate_profile(profile)
        if recording and not args.profile and "judge_credit_rule_version" in profile:
            # A recipe or starting profile cannot identify which producer actually ran.
            profile = profile.copy()
            del profile["judge_credit_rule_version"]
        if recording and args.judge_credit_rule_version is not None:
            rule = args.judge_credit_rule_version
            if profile.get("judge_credit_rule_version", rule) != rule:
                parser.error("--judge-credit-rule-version conflicts with the measured profile")
            profile = {**profile, "judge_credit_rule_version": rule}
        if args.execution_cohort:
            if profile.get("execution_cohort", args.execution_cohort) != args.execution_cohort:
                parser.error("--execution-cohort conflicts with the profile")
            profile = {**profile, "execution_cohort": args.execution_cohort}
        if args.hardware and not args.config and args.hardware != profile["hardware"]:
            parser.error("--hardware conflicts with the selected profile")
        unknown_mesh = profile["layout"].startswith(UNVERIFIED_MESH)
        if recording:
            if unknown_mesh:
                parser.error("Recording a timing requires the admitted mesh in the config or measured --profile")
            replicate = args.replicate
            if args.config:
                seeds = workload.seeds
                if any(seed is not None for seed in seeds):
                    native_replicate = "seeds-" + "-".join(map(str, seeds))
                    if replicate and replicate != native_replicate:
                        parser.error(f"Config seeds already identify replicate {native_replicate!r}")
                    replicate = native_replicate
            row = capture(
                args.trace,
                block_id=args.block,
                replicate=replicate,
                evidence=args.evidence,
                profile=profile,
                trainer_nodes=args.trainer_nodes,
                inference_nodes=args.inference_nodes,
                service_nodes=args.service_nodes,
                first_step=args.first_step,
                last_step=args.last_step,
            )
            result = {"record": str(save_record(args.feedback_dir, row))}
        else:
            studies, priors = catalog_evidence(catalog)
            warnings = []
            for study in load_studies(args.feedback_dir, warnings):
                studies.append({**study, "study_id": "feedback/" + study["study_id"]})
            result = recommend(
                profile,
                max_nodes=args.max_nodes,
                service_nodes=args.service_nodes,
                studies=[] if unknown_mesh else studies,
                priors=[] if unknown_mesh else priors,
            )
            if unknown_mesh:
                warnings.append(
                    "Provisional whole-node split. Elastic selects the trainer mesh at admission; "
                    "supply that geometry before comparing measured capacity."
                )
            result["limitations"].extend(warnings)
            result["profile"] = profile
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
