"""Build and check the native config wheel in a fresh, isolated CPU environment.

All selected versions are constrained to the component lock; the four native
packages use the same immutable Git sources. No training wheel is installed.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="New directory for the isolated install and logs; kept for inspection."
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    # Renderers requires the project's reviewed Harmony build even without CUDA.
    # Confirm the prepared native toolchain before creating an install directory.
    subprocess.run([sys.executable, str(root / "internal/native_tls/prepare.py"), "check"], cwd=root, check=True)
    out = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix="proximax-slim-"))
    if args.output:
        out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ("PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)

    def run(command, cwd=out):
        subprocess.run(command, cwd=cwd, env=env, check=True)

    run(["uv", "lock", "--check", "--project", str(root)])
    project = tomllib.loads((root / "pyproject.toml").read_text())
    lock = tomllib.loads((root / "uv.lock").read_text())
    versions = {}
    for package in lock["package"]:
        if "version" in package:
            name, version = package["name"], package["version"]
            assert name not in versions or versions[name] == version, f"Ambiguous locked version for {name}"
            versions[name] = version
    constraints = out / "locked-versions.txt"
    constraints.write_text("".join(f"{name}=={version}\n" for name, version in sorted(versions.items())))
    run(["uv", "build", "--wheel", str(root / "packages/proximax-configs"), "--out-dir", str(out / "wheels")])
    (wheel,) = (out / "wheels").glob("*.whl")
    environment = out / ".venv"
    run(["uv", "venv", "--python", ">=3.12.16,<3.13", str(environment)])
    sources = [str(root / project["tool"]["uv"]["sources"]["openai-harmony"]["path"])]
    for name in ("verifiers", "renderers", "prime-pydantic-config", "reverse-text"):
        pin = project["tool"]["uv"]["sources"][name]
        source = f"{name} @ git+{pin['git']}@{pin['rev']}"
        if "subdirectory" in pin:
            source += f"#subdirectory={pin['subdirectory']}"
        sources.append(source)
    python = environment / "bin/python"
    run(["uv", "pip", "install", "--python", str(python), "--constraint", str(constraints), str(wheel), *sources])
    run(["uv", "pip", "check", "--python", str(python)])
    installed = json.loads(
        subprocess.check_output(
            ["uv", "pip", "list", "--python", str(python), "--format", "json"], cwd=out, env=env, text=True
        )
    )
    for package in installed:
        assert versions.get(package["name"]) == package["version"], package
    (out / "installed-versions.json").write_text(json.dumps(installed, indent=2) + "\n")
    command = [
        "uv",
        "run",
        "--no-project",
        "--no-sync",
        "--python",
        str(python),
        str(root / "scripts/check_install.py"),
        "--slim",
        "--environment",
        str(environment),
    ]
    with (out / "result.json").open("w") as result:
        subprocess.run(command, cwd=out, env=env, stdout=result, check=True)
    print((out / "result.json").read_text())
    print(json.dumps({"evidence_directory": str(out)}))


if __name__ == "__main__":
    main()
