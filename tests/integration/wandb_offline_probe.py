"""Offline W&B SDK probe for the elastic provider hooks: real pinned `wandb`, Linux CPU, no network.

The unit tests drive the hooks against a recording double; this is the only entry that runs the
actual SDK through them. It is not collected by any test run. From the component environment:

    uv run --locked python -m tests.integration.wandb_offline_probe /tmp/elastic-wandb-probe

It forces offline mode, removes W&B credentials from its own environment, and prints one JSON
report: open → log → park → reopen as the next generation → log → terminal close, through the real
`WandbMonitor` and `finalize_stream`. Offline mode cannot show what the server does with a resumed
ID, the finish state or history ordering after `wandb sync`; those are reported as UNVERIFIED.
"""

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path


def main(scratch: Path) -> dict:
    for name in ("WANDB_API_KEY", "WANDB_SHARED_MODE", "WANDB_SHARED_RUN_ID", "WANDB_SHARED_LABEL"):
        os.environ.pop(name, None)
    os.environ.update(WANDB_MODE="offline", WANDB_SILENT="true", WANDB_DIR=str(scratch))
    scratch.mkdir(parents=True, exist_ok=False)

    import wandb

    from prime_rl.configs.shared import WandbConfig
    from prime_rl.utils.elastic_execution.metrics import CanonicalWriter
    from prime_rl.utils.monitor.wandb import WandbMonitor, finalize_stream

    report = {"sdk_version": wandb.__version__, "mode": "offline", "network": "NOT_RUN", "stages": []}
    config = WandbConfig(project="elastic-offline-probe", name="probe")

    def stage(name, action):
        entry = {"stage": name, "ok": True}
        try:
            entry["observed"] = action()
        except Exception:
            entry.update(ok=False, error=traceback.format_exc(limit=3))
        report["stages"].append(entry)
        return entry["ok"]

    origin = time.time()

    def context(generation, attempt="probe-attempt"):
        return {
            "run_uid": "probe-run",
            "attempt_uid": attempt,
            "branch_id": attempt,
            "role": "trainer",
            "term": 1,
            "generation": generation,
            "incarnation": f"{attempt}-trainer-g{generation}",
            "canonical_dir": str(scratch / attempt / "canonical"),
            "metric_state_dir": str(scratch / attempt / "metric-state" / "trainer"),
            "metric_stream_id": hashlib.sha256(f"probe-run:{attempt}:trainer".encode()).hexdigest()[:32],
            "wandb_run_id": hashlib.sha256(f"probe-run:{attempt}:trainer".encode()).hexdigest()[:32],
            "metric_axis": "policy_update",
            "run_origin_epoch": origin,
        }

    monitors = {}

    def open_generation(slot, attempt="probe-attempt", *, generation=None):
        generation = slot if generation is None else generation
        writer = CanonicalWriter(context(generation, attempt))
        monitors[slot] = WandbMonitor(
            config, output_dir=scratch, run_config=config, elastic=writer.context, resumed=writer.resumed
        )
        writer.close()
        run = monitors[slot].wandb
        # `run.step` is the SDK's synthetic history index; component steps are the explicit "step" key.
        return {"run_id": run.id, "resumed": writer.resumed, "sdk_history_index_at_open": run.step}

    def log(generation, step):
        monitor = monitors[generation]
        monitor.log({"loss": 1.0 / step, "step": step}, step=step)
        monitor.log_event({"inference/agg/throughput": 10.0 * step}, axis="wall_time", step=time.time())
        return {"component_step": step, "sdk_history_index_after": monitor.wandb.step}

    if stage("open generation 0", lambda: open_generation(0)):
        stage("log update 1", lambda: log(0, 1))
        stage("park generation 0 (no final state)", lambda: monitors[0].close())
    if stage("reopen as generation 1 with the same stream ID", lambda: open_generation(1)):
        stage("log update 2", lambda: log(1, 2))
        stage("park generation 1", lambda: monitors[1].close())
    stage(
        "finalize the stopped source attempt before cold resume (outcome=cancelled)",
        lambda: finalize_stream(
            context(0)["wandb_run_id"],
            project=config.project,
            entity=None,
            outcome="cancelled",
            mode="offline",
            directory=scratch,
        ),
    )
    if stage(
        "cold attempt with a new stream grouped under the logical run",
        lambda: open_generation(2, "probe-cold-attempt", generation=0),
    ):
        stage("log update 3 after cold attempt", lambda: log(2, 3))
        stage("park cold attempt", lambda: monitors[2].close())
    stage(
        "terminal finalizer after every writer is gone (outcome=failed)",
        lambda: finalize_stream(
            context(0, "probe-cold-attempt")["wandb_run_id"],
            project=config.project,
            entity=None,
            outcome="failed",
            mode="offline",
            directory=scratch,
        ),
    )
    report["offline_run_directories"] = sorted(path.name for path in scratch.rglob("offline-run-*") if path.is_dir())
    report["attempt_streams"] = {}
    for attempt in ("probe-attempt", "probe-cold-attempt"):
        state = Path(context(0, attempt)["metric_state_dir"])
        bindings = state / "provider-axes.json"
        report["attempt_streams"][attempt] = {
            "axis_bindings": json.loads(bindings.read_text()) if bindings.exists() else None,
            "provider_stream_state": json.loads((state / "wandb-stream.json").read_text())
            if (state / "wandb-stream.json").exists()
            else None,
        }
    report["unverified"] = [
        "server-side merge of a reattached run ID and whether its history index continues",
        "the published finish state after a park (x_update_finish_state=False) and after the finalizer",
        "history ordering of explicit step keys with step_sync=False after `wandb sync`",
        "online init/log latency and failure behaviour",
    ]
    return report


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: wandb_offline_probe.py <new scratch directory>")
    result = main(Path(sys.argv[1]).resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
    sys.exit(0 if all(entry["ok"] for entry in result["stages"]) else 1)
