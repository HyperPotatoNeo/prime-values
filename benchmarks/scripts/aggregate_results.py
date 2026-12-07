#!/usr/bin/env python3
"""Aggregate benchmark results from multiple JSON files into markdown report."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from pydantic import Field

from prime_rl.utils.config import BaseConfig, cli

SHORTENED_ATTN_MAPPING = {
    "flash_attention_2": "FA2",
    "flash_attention_3": "FA3",
    "flash_attention_4": "FA4",
}


class AggregateConfig(BaseConfig):
    """Configuration for aggregating benchmark results."""

    artifacts_dir: Annotated[Path, Field(description="Directory containing benchmark JSON artifacts")]
    baselines_dir: Annotated[Path, Field(description="Directory containing baseline JSON artifacts")]
    output_markdown: Annotated[Path, Field(description="Output markdown file path")]
    regression_threshold: Annotated[float, Field(description="Regression threshold (default: 0.05 = 5%)")] = 0.05
    diff_display_threshold: Annotated[float, Field(description="Diff display threshold (default: 0.01 = 1%)")] = 0.01


def get_hardware(config: dict) -> str:
    num_gpus = config.get("num_gpus", 1)
    device_name = config.get("device_name") or "Unknown"
    return f"{num_gpus}x{device_name.removeprefix('NVIDIA ')}"


def get_training_type(config: dict) -> str:
    train_type = config.get("type", "unknown").upper()
    lora_rank = config.get("lora_rank")
    if lora_rank is not None:
        return f"{train_type} LoRA(r={lora_rank})"
    return f"{train_type} Full"


def get_config_key(config: dict) -> str:
    """Match workloads across software revisions. Keep new workload fields distinct by default."""
    metadata = {
        "output",
        "dry_run",
        "timeout",
        "docker_image",
        "commit_sha",
        "timestamp",
        "success",
        "error_reason",
        "time_taken",
    }
    workload = {key: value for key, value in config.items() if key not in metadata}
    if workload.get("device_name"):
        workload["device_name"] = workload["device_name"].removeprefix("NVIDIA ")
    for key, default in (("ep", 1), ("cp", 1), ("micro_batches", 2), ("fused_lm_head_token_chunk_size", None)):
        workload.setdefault(key, default)
    targets = workload.pop("selective_targets", None)
    if workload.get("ac") == "Selective":
        workload["selective_targets"] = sorted(set(targets)) if targets else None
    return json.dumps(workload, sort_keys=True, separators=(",", ":"))


def load_json_dir(directory: Path) -> list[dict]:
    """Load all JSON files from a directory."""
    results = []
    if not directory.exists():
        return results
    for f in directory.rglob("*.json"):
        try:
            results.append(json.loads(f.read_text()))
        except Exception as e:
            print(f"Warning: Failed to load {f}: {e}", file=sys.stderr)
    return results


def format_metric(
    value: float,
    baseline: float | None,
    threshold: float,
    diff_display_threshold: float,
    fmt: str,
    higher_is_better: bool = True,
) -> tuple[str, bool]:
    formatted = fmt.format(value)
    if baseline is None or baseline == 0:
        return formatted, False

    pct_change = (value - baseline) / baseline * 100
    is_regression = (value < baseline * (1 - threshold)) if higher_is_better else (value > baseline * (1 + threshold))

    if is_regression:
        return f"**{formatted}** :warning: ({pct_change:+.1f}%)", True
    elif abs(pct_change) >= diff_display_threshold * 100:
        return f"{formatted} ({pct_change:+.1f}%)", False
    return formatted, False


def sorting_key(x: dict) -> tuple:
    return (
        get_training_type(x["config"]),
        x["config"]["seq_len"],
        -x["metrics"]["throughput"]["mean"],
        get_hardware(x["config"]),
        x["config"].get("ac") or "",
        x["config"]["attention"],
    )


def generate_markdown(
    results: list[dict],
    baselines: dict[str, dict],
    threshold: float,
    diff_display_threshold: float,
) -> tuple[str, bool]:
    has_regressions = False

    by_model: dict[str, list[dict]] = {}
    for r in results:
        if r["config"]["success"]:
            model = r["config"]["model_name"]
            by_model.setdefault(model, []).append(r)

    successful = [r["config"] for rows in by_model.values() for r in rows]
    commits = {cfg.get("commit_sha") or "unknown" for cfg in successful}
    images = {cfg.get("docker_image") or "unknown" for cfg in successful}
    baseline_sources = {row["source"] for row in baselines.values() if "source" in row}

    lines = [
        "# Performance Benchmarks",
        "",
        "Prime Values benchmark results generated with `--bench`.",
        "",
        f"**Last Updated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ",
        f"**Commit:** {', '.join(sorted(commits)) or 'unknown'}  ",
        f"**Reported Docker image:** {', '.join(sorted(images)) or 'unknown'}",
        "",
        f"> :warning: indicates regression > {threshold * 100:.0f}% from baseline",
        f"> diffs shown when abs(change) >= {diff_display_threshold * 100:.1f}% (except regressions, which always show diffs)",
        "",
        "> Step time is the measured duration of a full optimizer update.",
        "",
    ]
    if len(baseline_sources) == 1:
        lines.extend([f"Baseline commit / reported image: {next(iter(baseline_sources))}", ""])

    for model, model_results in sorted(by_model.items()):
        lines.append(f"## {model.split('/')[-1]}")
        lines.append("")
        show_software = len(commits) > 1 or len(images) > 1
        columns = [
            "Type",
            "SeqLen",
            "Microbatches",
            "AC",
            "Head chunk",
            "Attn",
            "EP",
            "CP",
            "Hardware",
            "MFU",
            "TPS",
            "Step Time",
            "Peak Mem",
        ]
        if show_software:
            columns.append("Commit / image")
        if len(baseline_sources) > 1:
            columns.append("Baseline commit / image")
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "---|" * len(columns))

        for r in sorted(model_results, key=sorting_key):
            cfg, m = r["config"], r["metrics"]
            bl = baselines.get(get_config_key(cfg), {})

            mfu_str, mfu_reg = format_metric(
                m["mfu"]["mean"], bl.get("mfu"), threshold, diff_display_threshold, "{:.1f}%", True
            )
            tps_str, tps_reg = format_metric(
                m["throughput"]["mean"] / 1000,
                bl.get("throughput", 0) / 1000 if bl.get("throughput") else None,
                threshold,
                diff_display_threshold,
                "{:.2f}k",
                True,
            )
            step_str, step_reg = format_metric(
                m["step_time"]["mean"],
                bl.get("step_time"),
                threshold,
                diff_display_threshold,
                "{:.2f}s",
                False,
            )

            has_regressions = has_regressions or mfu_reg or tps_reg or step_reg
            attn = SHORTENED_ATTN_MAPPING.get(cfg["attention"], cfg["attention"])

            ac = cfg.get("ac") or "None"
            if ac == "Selective":
                ac += " (" + ", ".join(cfg.get("selective_targets") or ["trainer default"]) + ")"
            row = [
                get_training_type(cfg),
                cfg["seq_len"],
                cfg.get("micro_batches", 2),
                ac,
                cfg.get("fused_lm_head_token_chunk_size") or "trainer default",
                attn,
                cfg.get("ep", 1),
                cfg.get("cp", 1),
                get_hardware(cfg),
                mfu_str,
                tps_str,
                step_str,
                f"{m['peak_memory']['gib']:.1f} GiB",
            ]
            if show_software:
                row.append(f"{cfg.get('commit_sha') or 'unknown'} / {cfg.get('docker_image') or 'unknown'}")
            if len(baseline_sources) > 1:
                row.append(bl.get("source", "unmatched"))
            lines.append("| " + " | ".join(map(str, row)) + " |")
        lines.append("")

    failed = [r for r in results if not r["config"]["success"]]
    if failed:
        lines.append("## Failed Benchmarks")
        lines.append("")
        for r in failed:
            cfg = r["config"]
            error = (cfg.get("error_reason") or "Unknown error")[:200]
            lines.append(f"- **{cfg['model_name']}** ({get_training_type(cfg)}) on {get_hardware(cfg)}: {error}")
        lines.append("")

    return "\n".join(lines), has_regressions


def main():
    config = cli(AggregateConfig)

    results = load_json_dir(config.artifacts_dir)
    print(f"Loaded {len(results)} benchmark results", file=sys.stderr)

    baseline_results = load_json_dir(config.baselines_dir)
    baselines = {}
    ambiguous = set()
    for r in baseline_results:
        if r["config"]["success"]:
            m = r["metrics"]
            key = get_config_key(r["config"])
            measurement = {
                "mfu": m["mfu"]["mean"],
                "throughput": m["throughput"]["mean"],
                "step_time": m["step_time"]["mean"],
                "source": f"{r['config'].get('commit_sha') or 'unknown'} / {r['config'].get('docker_image') or 'unknown'}",
            }
            if key in baselines and baselines[key] != measurement:
                ambiguous.add(key)
            baselines[key] = measurement
    for key in ambiguous:
        del baselines[key]
    if ambiguous:
        print(f"Skipped {len(ambiguous)} workloads with conflicting baseline measurements", file=sys.stderr)
    print(f"Loaded {len(baselines)} baseline entries", file=sys.stderr)

    markdown, has_regressions = generate_markdown(
        results, baselines, config.regression_threshold, config.diff_display_threshold
    )
    config.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    config.output_markdown.write_text(markdown)
    print(f"Wrote markdown report to {config.output_markdown}", file=sys.stderr)

    successful = sum(1 for r in results if r["config"]["success"])
    print(f"\nSummary: {successful} successful, {len(results) - successful} failed benchmarks", file=sys.stderr)

    if has_regressions:
        Path("/tmp/prime-rl-benchmark-aggregate-has-regressions").touch()
        print("WARNING: Performance regressions detected!", file=sys.stderr)


if __name__ == "__main__":
    main()
