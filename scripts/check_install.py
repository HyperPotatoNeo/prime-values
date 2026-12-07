"""Verify installed dependency identities and real native config discovery."""

import argparse
import importlib.metadata as metadata
import inspect
import json
import sys
import tomllib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slim", action="store_true")
    parser.add_argument("--environment", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    locked = tomllib.loads((root / "uv.lock").read_text())
    versions = {p["name"]: p["version"] for p in locked["package"] if "version" in p}
    dependencies = {}
    for name in ("verifiers", "renderers", "prime-pydantic-config", "reverse-text"):
        dist = metadata.distribution(name)
        assert dist.version == versions[name], (name, dist.version, versions[name])
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        pin = project["tool"]["uv"]["sources"][name]
        assert direct.get("url") == pin["git"], (name, direct)
        assert direct.get("vcs_info", {}).get("commit_id") == pin["rev"], (name, direct)
        assert direct.get("subdirectory") == pin.get("subdirectory"), (name, direct)
        dependencies[name] = {"version": dist.version, "source": direct}

    if not args.slim:
        # scripts/install.sh installs these extras for automatic attention selection, so
        # they are required here. No CUDA code is imported.
        from prime_rl.utils.fa4_install import verified_fa4_interface

        for name in ("flash-attn-3", "flash-attn-4"):
            dist = metadata.distribution(name)  # PackageNotFoundError: rerun scripts/install.sh
            assert dist.version == versions[name], (name, dist.version, versions[name])
            dependencies[name] = {"version": dist.version}
        verified_fa4_interface()

    from pydantic_config import cli

    from prime_rl.configs.rl import RLConfig
    from prime_rl.utils.config import find_package_resource

    forbidden = ("torch", "transformers", "vllm", "wandb", "ring_flash_attn", "prime", "liger_kernel", "loguru")
    if args.slim:
        assert args.environment is not None
        assert Path(inspect.getfile(RLConfig)).resolve().is_relative_to(args.environment.resolve())
        assert not [name for name in forbidden if name in sys.modules]
        assert find_package_resource("templates") is None
    else:
        assert Path(inspect.getfile(RLConfig)).resolve().is_relative_to(root / "packages/proximax-configs/src")
        from prime_rl.orchestrator import episodes

        assert Path(episodes.__file__).resolve().is_relative_to(root / "src")

    paths = [root / "configs/native/reverse_text_policy.toml"]
    if not args.slim:
        paths = sorted((root / "configs/native").glob("*.toml"))
    configs = []
    for path in paths:
        config = cli(RLConfig, args=["@", str(path), "--slurm.job-name", "native-install-check"])
        assert config.slurm is not None and config.slurm.job_name == "native-install-check"
        if args.slim:
            assert config.slurm.template_path is None
            taskset = config.orchestrator.train.env[0].env.taskset
            assert type(taskset).__module__ == "reverse_text.taskset"
            assert Path(inspect.getfile(type(taskset))).resolve().is_relative_to(args.environment.resolve())
            assert not [name for name in forbidden if name in sys.modules]
        configs.append(path.name)
    print(
        json.dumps({"status": "passed", "slim": args.slim, "dependencies": dependencies, "configs": configs}, indent=2)
    )


if __name__ == "__main__":
    main()
