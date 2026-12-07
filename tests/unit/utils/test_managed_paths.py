"""Ordinary cleanup must preserve managed outputs, including nested namespaces."""

import pytest

from prime_rl.utils import pathing


@pytest.mark.parametrize("separate_checkpoint", [False, True])
def test_recursive_clean_rejects_managed_descendant_before_deleting_any_root(tmp_path, separate_checkpoint):
    output, checkpoint = tmp_path / "ordinary", tmp_path / "checkpoint-root"
    protected = (checkpoint if separate_checkpoint else output) / "managed-child"
    protected.mkdir(parents=True)
    (protected / pathing.ELASTIC_ROOT_MARKER).write_text("{}")
    sentinel = protected / "checkpoint"
    sentinel.write_bytes(b"preserve")
    output.mkdir(exist_ok=True)
    ordinary = output / "ordinary-data"
    ordinary.write_bytes(b"also preserve until preflight passes")
    with pytest.raises(ValueError, match="Managed elastic namespace"):
        pathing.validate_output_dir(
            output, resuming=False, clean=True, ckpt_output_dir=checkpoint if separate_checkpoint else None
        )
    assert sentinel.read_bytes() == b"preserve"
    assert ordinary.read_bytes() == b"also preserve until preflight passes"


def test_nonclean_parent_does_not_scan_descendants(tmp_path, monkeypatch):
    def no_walk(*args, **kwargs):
        raise AssertionError("Non-clean launch traversed its output tree")

    monkeypatch.setattr(pathing.os, "scandir", no_walk)
    pathing.validate_output_dir(tmp_path, resuming=False, clean=False)


def test_dry_run_refuses_managed_root_before_creating_preview(tmp_path):
    managed = tmp_path / "elastic"
    managed.mkdir()
    (managed / pathing.ELASTIC_ROOT_MARKER).write_text("{}")
    with pytest.raises(ValueError, match="Managed elastic namespace"):
        pathing.prepare_dry_run_output_dir(managed)
    assert list(tmp_path.iterdir()) == [managed]
    assert list(managed.iterdir()) == [managed / pathing.ELASTIC_ROOT_MARKER]


def test_future_step_cleanup_cannot_remove_a_nested_managed_namespace(tmp_path):
    protected = tmp_path / "rollouts/step_2/managed"
    protected.mkdir(parents=True)
    marker = protected / pathing.ELASTIC_ROOT_MARKER
    marker.write_text("{}")
    with pytest.raises(ValueError, match="Managed elastic namespace"):
        pathing.clean_future_steps(tmp_path, 1)
    assert marker.read_text() == "{}"
