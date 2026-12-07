"""Regression tests for TensorArena admission and certified .metadata SHA checks."""

import pickle
import re
import sys
from pathlib import Path

import pytest
import torch

from internal.elastic_run.checkpoint_stream import TensorArena
from internal.elastic_run.fixed_export import (
    ExportRequestError,
    OrdinaryConsumer,
    _certified_metadata,
    _poison_state_tensors,
)
from prime_rl.utils.elastic_execution.storage import artifact_manifest


def test_tensor_arena_rejects_excessive_scratch_before_mapping(tmp_path: Path):
    with pytest.raises((OSError, ValueError, RuntimeError)):
        with TensorArena(tmp_path, 1 << 60):
            pass
    assert list(tmp_path.iterdir()) == []


def test_tensor_arena_blocks_unimplemented_large_anonymous_factories(tmp_path: Path):
    with TensorArena(tmp_path, 4 << 20):
        with pytest.raises((MemoryError, RuntimeError, ValueError, NotImplementedError)):
            torch.arange(2 << 20, dtype=torch.float32)
        with pytest.raises((MemoryError, RuntimeError, ValueError, NotImplementedError)):
            torch.tensor(bytearray(5 << 20), dtype=torch.uint8)


def test_certified_metadata_checks_sha_before_unpickle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    authentic_obj = {"step": 1, "tag": "aaaa"}
    tampered_obj = {"step": 1, "tag": "bbbb"}
    authentic = pickle.dumps(authentic_obj)
    tampered = pickle.dumps(tampered_obj)
    assert len(tampered) == len(authentic) and tampered != authentic

    meta = tmp_path / ".metadata"
    meta.write_bytes(authentic)
    artifacts = artifact_manifest(
        tmp_path, [".metadata"], identity={"step": 1}, required_identity=("step",), integer_identity=("step",)
    )

    real_loads = pickle.loads
    calls: list[bytes] = []

    def spy_loads(data: bytes, *args, **kwargs):
        calls.append(data)
        return real_loads(data, *args, **kwargs)

    monkeypatch.setattr(pickle, "loads", spy_loads)

    meta.write_bytes(tampered)
    with pytest.raises(ValueError):
        _certified_metadata(tmp_path, artifacts)
    assert calls == []

    meta.write_bytes(authentic)
    loaded = _certified_metadata(tmp_path, artifacts)
    assert len(calls) == 1
    assert calls[0] == authentic
    assert loaded == authentic_obj


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (torch.bool, [False, True, False, True]),
        (torch.uint8, [0, 1, 2, 255]),
        (torch.uint16, [0, 1, 2, 65535]),
        (torch.uint32, [0, 1, 2, 2**32 - 1]),
        (torch.uint64, [0, 1, 2, 2**64 - 1]),
        (torch.int8, [-128, -1, 0, 1, 127]),
        (torch.int16, [-32768, 0, 1, 32767]),
        (torch.int32, [-10, 0, 1, 42]),
        (torch.int64, [-1, 0, 1, 1024]),
    ],
)
def test_poison_state_tensors_integral_and_bool_with_alias(dtype, values):
    source = torch.tensor(values, dtype=dtype)
    target = torch.clone(source)
    state = {"values": target, "alias": target}
    expected = {"values": torch.clone(source), "alias": torch.clone(source)}

    _poison_state_tensors(state, expected=expected)

    # Independently saved values are unchanged.
    assert torch.equal(source, torch.tensor(values, dtype=dtype))
    assert torch.equal(expected["values"], source)
    assert torch.equal(expected["alias"], source)

    # Aliases and tensor identity/metadata remain intact.
    assert state["values"] is target
    assert state["alias"] is state["values"]
    assert state["values"].dtype == dtype
    assert state["values"].shape == source.shape

    # Every local element differs from its original value without assuming a specific poison formula.
    assert torch.all(state["values"] != source)
    assert torch.all(state["alias"] != source)


@pytest.mark.parametrize(
    ("bundle", "expected_message"),
    [
        pytest.param(
            {
                "request": {"trainer": {"model": {}}},
                "value_selection": {"mode": "none"},
            },
            "Fixed export requires trainer.model.optim_cpu_offload=false",
            id="omitted_policy_resolves_true_default",
        ),
        pytest.param(
            {
                "request": {
                    "trainer": {"model": {"optim_cpu_offload": False}},
                    "value_function": {"model": {"optim_cpu_offload": True}},
                },
                "value_selection": {"mode": "checkpoint"},
            },
            "Fixed export requires value_function.model.optim_cpu_offload=false",
            id="independent_critic_explicit_true",
        ),
    ],
)
def test_preflight_rejects_optim_cpu_offload_before_estimator(monkeypatch, bundle, expected_message):
    estimator_entered = False

    def _forbid_estimator(*args, **kwargs):
        nonlocal estimator_entered
        estimator_entered = True
        raise AssertionError("estimate_export_state must not be entered")

    monkeypatch.setattr(
        sys.modules[OrdinaryConsumer.__module__],
        "estimate_export_state",
        _forbid_estimator,
    )

    consumer = OrdinaryConsumer(
        "/export/new_root",
        site={"python": "/usr/bin/python3", "source_root": "/src"},
        max_state_bytes=1 << 30,
        timeout_seconds=10,
        scratch_dir="/export/scratch",
    )

    with pytest.raises(ExportRequestError, match=re.escape(expected_message)):
        consumer.preflight(bundle)

    assert not estimator_entered
