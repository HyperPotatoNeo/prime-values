"""Campaign entrypoint: retain compact local metrics alongside online W&B."""

import json
import os
import random
import runpy
import sys
import time
from pathlib import Path


def main():
    role, config_path = sys.argv[1:]
    seed = int(os.environ["NEMOTRON_SEED"])
    random.seed(seed)
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    from prime_rl.utils.monitor.wandb import WandbMonitor

    original = WandbMonitor.log
    path = Path(os.environ["NEMOTRON_METRICS_FILE"])

    def record(metrics, step):
        if int(os.environ.get("RANK", "0")) == 0:
            with path.open("a") as stream:
                stream.write(json.dumps(dict(at=time.time(), step=step, metrics=metrics)) + "\n")

    def log(self, metrics, step):
        record(metrics, step)
        return original(self, metrics, step)

    WandbMonitor.log = log
    if role == "orchestrator":
        from prime_rl.orchestrator.periodic_logger import PeriodicLogger

        original_init = PeriodicLogger.__init__

        def init(self, **kwargs):
            collect = kwargs["collect"]

            def captured_collect():
                body, payload = collect()
                record(payload, None)
                return body, payload

            kwargs["collect"] = captured_collect
            original_init(self, **kwargs)

        PeriodicLogger.__init__ = init
        from .run_orchestrator import main as orchestrator

        sys.argv = ["orchestrator", config_path]
        orchestrator()
    elif role == "trainer":
        from .checkpoint_restore import install_text_checkpoint_restore

        install_text_checkpoint_restore()
        sys.argv = ["trainer", "@", config_path]
        runpy.run_module("prime_rl.entrypoints.trainer", run_name="__main__")
    else:
        raise ValueError(role)


if __name__ == "__main__":
    main()
