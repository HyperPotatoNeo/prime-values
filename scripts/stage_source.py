"""Stage the tracked Proximax subtree at a Git revision, with its elastic source manifest."""

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

COMPONENT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(COMPONENT / "src"), str(COMPONENT)]

from internal.elastic_run.source import write_manifest  # noqa: E402


def git(directory, *args):
    return subprocess.check_output(["git", "-C", directory, *args], text=True).strip()


def stage(component, revision, destination, *, full_source=False):
    """Publish a fresh directory containing source/ and a manifest outside that tree."""
    repo = Path(git(component, "rev-parse", "--show-toplevel"))
    prefix = component.resolve().relative_to(repo.resolve())
    resolved = git(repo, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{object}}")
    # Archive the tree object even for a standalone checkout. A commit archive
    # can substitute commit metadata into files marked export-subst.
    tree = git(repo, "rev-parse", f"{resolved}^{{tree}}" if prefix == Path(".") else f"{resolved}:{prefix.as_posix()}")
    project = tomllib.loads(git(repo, "show", f"{resolved}:{(prefix / 'pyproject.toml').as_posix()}"))
    if project["project"]["name"] != "proximax":
        raise ValueError("The selected revision must contain the Proximax project at this checkout path")
    destination = destination.absolute()
    # The final manifest marks a completed installation. Exclusive directory creation also
    # prevents two launchers or retries from modifying a previous stage.
    destination.mkdir()
    try:
        source = destination / "source"
        source.mkdir()
        # Git archive can silently omit export-ignore paths and gitlinks. A
        # worker needs the complete tracked project, including nested packages.
        tracked = subprocess.check_output(["git", "-C", repo, "ls-tree", "-rz", "--name-only", tree])
        expected_paths = set(tracked.decode("utf-8").split("\0")[:-1])
        archive_args = ["git", "-C", repo, "archive", "--format=tar", tree]
        if not full_source:
            # Omit only the project-level verification suite. Tests inside
            # native dependencies or content-pinned import roots stay staged.
            expected_paths = {name for name in expected_paths if not name.startswith("tests/")}
            archive_args.extend(["--", ":(top,exclude,literal)tests"])
        with tempfile.TemporaryFile() as archive:
            subprocess.run(archive_args, stdout=archive, check=True)
            archive.seek(0)
            with tarfile.open(fileobj=archive, mode="r:") as stream:

                def regular(member, target):
                    if not (member.isfile() or member.isdir()):
                        raise ValueError(f"Unsupported Git entry in source snapshot: {member.name}")
                    return tarfile.data_filter(member, target)

                stream.extractall(source, filter=regular)
        actual_paths = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
        if actual_paths != expected_paths:
            raise ValueError("Source archive differs from the tracked project file list")
        return write_manifest(source, destination / "source.manifest.json", revision=resolved)
    except BaseException:
        # Only remove the private, newly created destination of this invocation.
        shutil.rmtree(destination)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New staging directory on the destination filesystem")
    parser.add_argument("--revision", required=True, help="Reviewed Git commit or tree containing this component")
    parser.add_argument(
        "--full-source", action="store_true", help="Include the root tests/ suite and integration probes"
    )
    args = parser.parse_args()
    print(json.dumps(stage(COMPONENT, args.revision, args.destination, full_source=args.full_source), sort_keys=True))


if __name__ == "__main__":
    main()
