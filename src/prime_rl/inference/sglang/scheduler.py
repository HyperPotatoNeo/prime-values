"""Confirm fixed and elastic SGLang weight operations on every tensor-parallel rank."""

import os
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from uuid import UUID


def certificate(rid: str) -> str:
    return f"[prime-rl-tp-complete:{rid}]"


def label_receipt() -> Path:
    return Path(os.environ["PV_SGL_GROUP_FILE"]).with_name("elastic-label")


def _rank_failure(group, request, tp_size, stage, error):
    import torch.distributed as dist

    rid = request.rid
    if not isinstance(rid, str) or UUID(hex=rid).hex != rid:
        raise RuntimeError("SGLang weight operation requires a unique request id")
    key = (type(request).__name__, rid, stage)
    if dist.get_world_size(group) != tp_size:
        raise RuntimeError("SGLang weight confirmation group differs from the assigned TP size")
    votes = [(key, error)]
    if tp_size > 1:
        votes = [None] * tp_size
        dist.all_gather_object(votes, (key, error), group=group)
    return next(
        (
            f"TP rank {rank}: {reason or 'completed a different weight operation'}"
            for rank, (other, reason) in enumerate(votes)
            if other != key or reason is not None
        ),
        None,
    )


def certify(result, group, request, *, tp_size, local_version=None, error=None):
    """The native reply socket belongs to TP0. Gather the final rank outcomes before it replies."""
    rid = request.rid
    expected = getattr(request, "weight_version", None) or getattr(request, "new_version", None)
    if getattr(result, "success", True) is not True:
        error = str(result.message)[:300] or "native operation failed"
    elif expected is not None and local_version != expected:
        error = "scheduler did not install the requested weight version"
    failure = _rank_failure(group, request, tp_size, "complete", error)
    if hasattr(result, "success"):
        result.success = failure is None
        result.message = f"{failure or result.message} {certificate(rid)}"
    elif failure is not None:
        # The native base label has no error field. Never send an acknowledgement.
        raise RuntimeError(failure)
    return result


def _certify_update(result, updater, recv_req):
    from sglang.srt.runtime_context import get_serving

    return certify(
        result,
        updater.tp_cpu_group,
        recv_req,
        tp_size=int(os.environ["PV_SGL_TP"]),
        local_version=get_serving().weight_version,
    )


_policy_tensor_request = ContextVar("policy_tensor_request", default=None)


def _certify_tensor(original, updater, recv_req):
    from prime_rl.inference.sglang.elastic import ELASTIC_APPLY_LOADER, ELASTIC_INIT_LOADER
    from prime_rl.inference.sglang.protocol import APPLY_LOADER, INITIALIZE_LOADER

    if recv_req.load_format in (INITIALIZE_LOADER, APPLY_LOADER, ELASTIC_INIT_LOADER, ELASTIC_APPLY_LOADER):
        token = _policy_tensor_request.set((recv_req, updater.tp_cpu_group))
        try:
            result = original(updater, recv_req)
        finally:
            _policy_tensor_request.reset(token)
    else:
        result = original(updater, recv_req)
    return _certify_update(result, updater, recv_req)


def _vote_policy_load(original, updater, named_tensors, load_format=None):
    scope = _policy_tensor_request.get()
    if scope is None:
        return original(updater, named_tensors, load_format)
    request, group = scope
    try:
        if load_format != request.load_format:
            raise RuntimeError("Policy loader differs from the scheduler request")
        success, message = original(updater, named_tensors, load_format)
        error = None if success is True else str(message) or "native tensor load failed"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    # SGLang updates its session, version and KV cache only upon success, then always
    # enters a TP barrier. All ranks must take the same branch before that barrier.
    failure = _rank_failure(group, request, int(os.environ["PV_SGL_TP"]), "loader", error and error[:300])
    return (False, failure) if failure else (True, message)


def _certify_disk(original, updater, recv_req):
    from prime_rl.inference.sglang.weight_coverage import verified_file_loads

    model = updater.tp_worker.model_runner.model
    before = verified_file_loads(model)
    try:
        result = original(updater, recv_req)
    except Exception as error:
        # The native rollback reopens the rejected checkpoint and may itself raise.
        # The rank may already have mutated weights. Vote failure before TP0 replies.
        from sglang.srt.managers.io_struct import UpdateWeightFromDiskReqOutput

        result = UpdateWeightFromDiskReqOutput(success=False, message=f"Native disk update raised {error!r}")
    if result.success and (
        before == 0 or updater.tp_worker.model_runner.model is not model or verified_file_loads(model) != before + 1
    ):
        result.success = False
        result.message = "native scheduler used a model or file loader without complete policy coverage"
    return _certify_update(result, updater, recv_req)


def _certify_label(result, scheduler, recv_req):
    import torch.distributed as dist

    from prime_rl.inference.sglang.weight_coverage import verified_file_loads
    from sglang.srt.runtime_context import get_serving

    group = scheduler.tp_group.cpu_group
    certify(
        result,
        group,
        recv_req,
        tp_size=int(os.environ["PV_SGL_TP"]),
        local_version=get_serving().weight_version,
        error=None if verified_file_loads(scheduler.tp_worker.model_runner.model) else "no verified base policy",
    )
    if dist.get_rank(group) == 0:
        # The native label API has no reply payload. Record the current quorum before the lead
        # scheduler releases its IPC acknowledgement. The directory belongs to this process group.
        path = label_receipt()
        temporary = path.with_suffix(".tmp")
        temporary.write_text(recv_req.rid)
        temporary.replace(path)
    return result


def _dispatch_epoch(original, scheduler, request):
    from prime_rl.inference.sglang.elastic import ACTIVATE_RPC

    if request.method != ACTIVATE_RPC:
        return original(scheduler, request)
    from prime_rl.inference.sglang.elastic_receiver import activate
    from sglang.srt.managers.io_struct import RpcReqOutput

    def vote(error):
        return certify(
            RpcReqOutput(success=error is None, message=error or ""),
            scheduler.tp_group.cpu_group,
            request,
            tp_size=int(os.environ["PV_SGL_TP"]),
        )

    return activate(request.parameters["number"], vote)


def _require_policy_sampler(_result, scheduler, *, expected):
    # ModelRunner.initialize constructs this instance; ModelRunner.sample uses it
    # for each decode. Check before the scheduler admits any rollout on this rank.
    actual = getattr(scheduler.tp_worker.model_runner, "sampler", None)
    if not isinstance(actual, expected):
        raise RuntimeError(
            f"SGLang rollout sampler expected {expected.__module__}.{expected.__qualname__}, "
            f"got {type(actual).__module__}.{type(actual).__qualname__}"
        )


class _PausedResult:
    """Process the one overlap result already launched when this rank paused."""

    def __init__(self, scheduler, serving):
        self.scheduler = scheduler
        self.serving = serving
        self.producer = serving.weight_version
        (self.queued,) = scheduler.result_queue  # The native single-stage overlap loop leaves one result.
        self.process = scheduler.process_batch_result
        self.had_instance_handler = "process_batch_result" in vars(scheduler)

    def __call__(self, batch, result):
        from sglang.srt.utils.weight_versions import record_weight_version_events

        if batch is not self.queued[0] or result is not self.queued[1]:
            raise RuntimeError("SGLang resumed with a different pending batch result")
        if self.had_instance_handler:
            self.scheduler.process_batch_result = self.process
        else:
            del self.scheduler.process_batch_result
        if self.serving.weight_version == self.producer:
            return self.process(batch, result)

        # Native streaming can finish a request inside this call. Its terminal metadata
        # must see the producing version. Other requests may append zero or more tokens.
        with self.serving.override(weight_version=self.producer):
            outcome = self.process(batch, result)
        record_weight_version_events(batch.reqs, old_version=self.producer)
        return outcome


def _retain_paused_result(_result, scheduler, recv_req):
    if recv_req.mode != "in_place":
        return

    # begin_weight_update can already mutate packed weights. Fence all streams on
    # this rank before the scheduler dispatches the next control operation.
    scheduler.device_module.synchronize()
    if scheduler.result_queue and not isinstance(scheduler.process_batch_result, _PausedResult):
        from sglang.srt.runtime_context import get_serving

        # Keep the native queue and last_batch intact: the next planning step
        # still owns chunk stashing, prefill merging and decode scheduling.
        scheduler.process_batch_result = _PausedResult(scheduler, get_serving())


def _run_scheduler(managed, *args, **kwargs):
    """Install the policy hooks before the native scheduler binds its IPC dispatch table."""
    from prime_rl.inference.sglang.sampling import install_policy_sampler

    expected_sampler = install_policy_sampler()
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler import run_scheduler_process as run_native
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
    from sglang.srt.model_loader.loader import DefaultModelLoader
    from sglang.srt.plugins import load_plugins
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    # Both workers need the same publication boundary and all-rank load confirmation.
    check_sampler = partial(_require_policy_sampler, expected=expected_sampler)
    targets = [
        (Scheduler, "init_tp_model_worker", check_sampler, HookType.AFTER),
        (Scheduler, "pause_generation", _retain_paused_result, HookType.AFTER),
        (SchedulerWeightUpdaterManager, "begin_weight_update", _certify_update, HookType.AFTER),
        (SchedulerWeightUpdaterManager, "update_weights_from_tensor", _certify_tensor, HookType.AROUND),
        (WeightUpdater, "update_weights_from_tensor", _vote_policy_load, HookType.AROUND),
        (SchedulerWeightUpdaterManager, "end_weight_update", _certify_update, HookType.AFTER),
    ]
    if managed:
        from prime_rl.inference.sglang.weight_coverage import checked_file_load

        targets.extend(
            [
                (DefaultModelLoader, "load_weights_only", checked_file_load, HookType.AROUND),
                (SchedulerWeightUpdaterManager, "update_weights_from_disk", _certify_disk, HookType.AROUND),
                (Scheduler, "handle_update_weight_version", _certify_label, HookType.AFTER),
                (Scheduler, "handle_rpc_request", _dispatch_epoch, HookType.AROUND),
            ]
        )
    originals = [getattr(owner, name) for owner, name, _, _ in targets]
    for owner, name, hook, kind in targets:
        HookRegistry.register(f"{owner.__module__}.{owner.__name__}.{name}", hook, kind)
    load_plugins()
    HookRegistry.apply_hooks()  # Also install when the runtime already loaded its other plugins.
    for (owner, name, _, _), original in zip(targets, originals, strict=True):
        if getattr(owner, name) is original:
            # The native registry logs and skips an unsuccessful patch.
            raise RuntimeError(f"SGLang failed to install the TP weight certificate on {name}")
    return run_native(*args, **kwargs)


def run_scheduler_process(*args, **kwargs):
    return _run_scheduler(True, *args, **kwargs)


def run_fixed_scheduler(*args, **kwargs):
    return _run_scheduler(False, *args, **kwargs)
