"""A parent shell's managed context cannot activate a flag-false RL pipeline."""

import builtins
import os
import subprocess
from types import SimpleNamespace


def test_disabled_dispatch_preserves_parent_and_never_imports_elastic(monkeypatch):
    from prime_rl.entrypoints import rl as entrypoint

    monkeypatch.setenv("PRIME_ELASTIC_CONTEXT", "/stale/role.json")
    monkeypatch.setenv("PRIME_ELASTIC_OWNER_CONTEXT", "/stale/owner.json")
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith("prime_rl.utils.elastic_execution"):
            raise AssertionError("Flag-false dispatch imported elastic execution")
        return original_import(name, *args, **kwargs)

    def ordinary(config):
        assert os.environ["PRIME_ELASTIC_CONTEXT"] == "/stale/role.json"
        assert (
            entrypoint.ordinary_child_environment(
                {**os.environ, "PRIME_ELASTIC_CONTEXT": "/config/override.json", "USER_SETTING": "retained"}
            ).get("PRIME_ELASTIC_CONTEXT")
            is None
        )
        assert entrypoint.ordinary_child_environment({"USER_SETTING": "retained"}) == {"USER_SETTING": "retained"}
        return "ordinary-result"

    monkeypatch.setattr(entrypoint, "rl_fixed", ordinary)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert entrypoint.rl(SimpleNamespace(elastic_execution=False)) == "ordinary-result"
    assert os.environ["PRIME_ELASTIC_CONTEXT"] == "/stale/role.json"
    assert os.environ["PRIME_ELASTIC_OWNER_CONTEXT"] == "/stale/owner.json"


def test_manual_slurm_script_clears_inherited_context_after_scheduler_directives(tmp_path):
    from prime_rl.entrypoints import rl as entrypoint

    template = tmp_path / "job.j2"
    template.write_text(
        "#!/bin/bash\n#SBATCH --nodes=1\n"
        'test -z "${PRIME_ELASTIC_CONTEXT+x}${PRIME_ELASTIC_OWNER_CONTEXT+x}" || exit 1\n'
        "printf clean\n"
    )
    config = SimpleNamespace(
        slurm=SimpleNamespace(template_path=template, template_vars={}),
        deployment=SimpleNamespace(type="single_node", gpus_per_node=8),
        inference=None,
        value_function=None,
        output_dir=tmp_path,
        trainer=SimpleNamespace(env_vars={}),
        orchestrator=SimpleNamespace(env_vars={}),
        env_vars={},
    )
    path = tmp_path / "job.sh"
    entrypoint.write_slurm_script(config, tmp_path, path)
    text = path.read_text()
    assert text.index("#SBATCH") < text.index("unset") < text.index("test -z")
    result = subprocess.run(
        ["bash", str(path)],
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PRIME_ELASTIC_CONTEXT": "/stale/role.json",
            "PRIME_ELASTIC_OWNER_CONTEXT": "/stale/owner.json",
        },
    )
    assert result.stdout == "clean"
