"""Version replay for an overlap result straddling an in-place policy publication."""

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from prime_rl.inference.sglang.scheduler import _retain_paused_result

context = pytest.importorskip("sglang.srt.runtime_context", reason="Requires the pinned SGLang runtime")
from sglang.srt.utils.weight_versions import compute_weight_version_spans, record_weight_version_events  # noqa: E402


def spans(req):
    values = compute_weight_version_spans(
        req.weight_version_events, context.get_serving().weight_version, len(req.output_ids)
    )
    return [(span.version, span.start, span.end) for span in values]


class Scheduler:
    def __init__(self, initial_lengths):
        reqs = [SimpleNamespace(output_ids=[1] * length, weight_version_events=[]) for length in initial_lengths]
        self.last_batch = SimpleNamespace(reqs=reqs)
        # The native queue has its own batch copy sharing request objects with last_batch.
        self.batch = SimpleNamespace(reqs=list(reqs))
        self.result_queue = deque()
        self.device_module = Mock()

    def process_batch_result(self, batch, new_tokens):
        for req, tokens in zip(batch.reqs, new_tokens, strict=True):
            req.output_ids.extend(tokens)
        # Native terminal streaming reads the installed version inside result processing.
        return [spans(req) for req in batch.reqs]

    def publish(self, version):
        # The pinned scheduler closes known outputs at their pre-result lengths.
        serving = context.get_serving()
        if serving.weight_version != version:
            record_weight_version_events(self.last_batch.reqs, old_version=serving.weight_version)
            serving._set("weight_version", version)


@pytest.fixture
def serving(monkeypatch):
    bag = context._ConfigBag("serving")
    bag._set("weight_version", "0")
    monkeypatch.setattr(context, "get_serving", lambda: bag)
    return bag


def test_overlap_publications_use_actual_commits_and_preserve_native_batches(serving):
    # Decode tail, finishing first prefill, mid-chunk prefill and discarded overshoot.
    scheduler = Scheduler([2, 0, 0, 1])
    old_result = ([2], [3], [], [])
    scheduler.result_queue.append((scheduler.batch, old_result))
    last = scheduler.last_batch
    pause = SimpleNamespace(mode="in_place")
    _retain_paused_result(None, scheduler, pause)
    scheduler.device_module.synchronize.assert_called_once_with()
    scheduler.publish("1")
    scheduler.publish("1")
    _retain_paused_result(None, scheduler, pause)
    scheduler.publish("2")
    assert scheduler.last_batch is last
    assert scheduler.result_queue[0][0] is scheduler.batch

    observed = scheduler.process_batch_result(*scheduler.result_queue.popleft())
    assert observed == [[("0", 0, 3)], [("0", 0, 1)], [("0", 0, 0)], [("0", 0, 1)]]
    assert serving.weight_version == "2"
    assert "process_batch_result" not in vars(scheduler)

    # A completed request needs no subsequent processing. Continue the other three rows.
    live = SimpleNamespace(reqs=[last.reqs[i] for i in (0, 2, 3)])
    assert scheduler.process_batch_result(live, ([4], [5], [6])) == [
        [("0", 0, 3), ("2", 3, 4)],
        [("2", 0, 1)],
        [("0", 0, 1), ("2", 1, 2)],
    ]


@pytest.mark.parametrize("publish", [False, True])
def test_restore_instance_processor_and_serving_version_after_error(serving, publish):
    scheduler = Scheduler([0])
    result = object()
    scheduler.result_queue.append((scheduler.batch, result))

    def failing(batch, actual):
        assert (batch, actual) == (scheduler.batch, result)
        assert serving.weight_version == "0"
        raise ValueError("result failed")

    scheduler.process_batch_result = failing
    _retain_paused_result(None, scheduler, SimpleNamespace(mode="in_place"))
    if publish:
        scheduler.publish("1")
    with pytest.raises(ValueError, match="result failed"):
        scheduler.process_batch_result(*scheduler.result_queue.popleft())
    assert scheduler.process_batch_result is failing
    assert serving.weight_version == ("1" if publish else "0")


def test_empty_and_retracted_pauses_keep_native_processor():
    scheduler = Scheduler([])
    _retain_paused_result(None, scheduler, SimpleNamespace(mode="retract"))
    scheduler.device_module.synchronize.assert_not_called()
    _retain_paused_result(None, scheduler, SimpleNamespace(mode="in_place"))
    scheduler.device_module.synchronize.assert_called_once_with()
    assert "process_batch_result" not in vars(scheduler)
