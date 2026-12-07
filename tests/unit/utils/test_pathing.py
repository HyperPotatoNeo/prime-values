import pytest

from prime_rl.utils.pathing import validate_output_dir


def test_nonexistent_dir_passes(tmp_path):
    output_dir = tmp_path / "does_not_exist"
    validate_output_dir(output_dir, resuming=False, clean=False)


def test_empty_dir_passes(tmp_path):
    output_dir = tmp_path / "empty"
    output_dir.mkdir()
    validate_output_dir(output_dir, resuming=False, clean=False)


def test_dir_with_only_logs_passes(tmp_path):
    output_dir = tmp_path / "has_logs"
    output_dir.mkdir()
    (output_dir / "logs").mkdir()
    (output_dir / "logs" / "trainer.log").touch()
    validate_output_dir(output_dir, resuming=False, clean=False)


def test_dir_with_checkpoints_raises(tmp_path):
    output_dir = tmp_path / "has_ckpt"
    output_dir.mkdir()
    (output_dir / "checkpoints").mkdir()
    (output_dir / "checkpoints" / "step_0").mkdir()
    with pytest.raises(FileExistsError, match="already contains checkpoints"):
        validate_output_dir(output_dir, resuming=False, clean=False)


def test_dir_with_checkpoints_passes_when_resuming(tmp_path):
    output_dir = tmp_path / "has_ckpt"
    output_dir.mkdir()
    (output_dir / "checkpoints").mkdir()
    (output_dir / "checkpoints" / "step_0").mkdir()
    validate_output_dir(output_dir, resuming=True, clean=False)


def test_dir_with_checkpoints_cleaned_when_flag_set(tmp_path):
    output_dir = tmp_path / "has_ckpt"
    output_dir.mkdir()
    (output_dir / "checkpoints").mkdir()
    (output_dir / "checkpoints" / "step_0").mkdir()
    (output_dir / "logs").mkdir()

    validate_output_dir(output_dir, resuming=False, clean=True)

    assert not output_dir.exists()


def test_clean_on_nonexistent_dir_is_noop(tmp_path):
    output_dir = tmp_path / "does_not_exist"
    validate_output_dir(output_dir, resuming=False, clean=True)
    assert not output_dir.exists()


def test_existing_producer_path_does_not_list_directory(tmp_path, monkeypatch):
    from prime_rl.utils import pathing

    path = tmp_path / "ready"
    path.write_bytes(b"complete")

    def unexpected_listdir(_):
        raise AssertionError("Existing paths must retain the stat fast path")

    monkeypatch.setattr(pathing.os, "listdir", unexpected_listdir)
    assert pathing.path_exists_fresh(path)


def test_missing_ancestors_are_refreshed_before_atomic_publication(tmp_path, monkeypatch):
    from pathlib import Path

    from prime_rl.utils import pathing

    parent = tmp_path / "new_run" / "step_1"
    parent.mkdir(parents=True)
    path = parent / "batch.bin"
    pending = path.with_suffix(".tmp")
    pending.write_bytes(b"complete batch")
    assert not pathing.path_exists_fresh(path)
    pending.replace(path)
    # Model negative dentries on this client; directory reads are still real.
    stale = {parent.parent, parent, path}
    original_exists, original_listdir = Path.exists, pathing.os.listdir
    refreshed = []

    def cached_exists(candidate):
        return candidate not in stale and original_exists(candidate)

    def revalidate(directory):
        names = original_listdir(directory)
        refreshed.append(directory)
        stale.difference_update(directory / name for name in names)
        return names

    monkeypatch.setattr(Path, "exists", cached_exists)
    monkeypatch.setattr(pathing.os, "listdir", revalidate)
    assert pathing.path_exists_fresh(path)
    assert refreshed == [tmp_path, parent.parent, parent]
    assert path.read_bytes() == b"complete batch"


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_refresh_distinguishes_disappearing_parent_from_access_errors(tmp_path, monkeypatch, error):
    from prime_rl.utils import pathing

    def unreadable(_):
        raise error("parent changed while checking")

    monkeypatch.setattr(pathing.os, "listdir", unreadable)
    if error is FileNotFoundError:
        assert not pathing.path_exists_fresh(tmp_path / "missing")
    else:
        with pytest.raises(PermissionError):
            pathing.path_exists_fresh(tmp_path / "missing")
