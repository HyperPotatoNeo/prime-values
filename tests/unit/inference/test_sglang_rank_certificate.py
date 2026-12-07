"""A tensor-parallel worker must never certify the lead scheduler's vote alone."""

import asyncio
import json
import os
import sys
from datetime import timedelta
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest


def _scheduler(rank, root):
    import torch.distributed as dist

    from prime_rl.inference.sglang.scheduler import certificate, certify

    root = Path(root)
    dist.init_process_group(
        "gloo",
        init_method=(root / "group").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        records = {}
        for case in ("all_loaded", "flush_refused", "wrong_version", "late_ack"):
            late = rank == 1 and case == "late_ack"
            request = SimpleNamespace(rid=("b" if late else "a") * 32, weight_version="21")
            flushed = rank == 0 or case != "flush_refused"
            response = SimpleNamespace(success=flushed, message="ok" if flushed else "KV flush failed")
            version = "20" if rank == 1 and case == "wrong_version" else "21"
            receipt = certify(response, dist.group.WORLD, request, tp_size=2, local_version=version)
            assert receipt.message.endswith(certificate(request.rid))
            records[case] = [receipt.success, receipt.message.removesuffix(" " + certificate(request.rid))]
        from prime_rl.inference.sglang.elastic import ELASTIC_APPLY_LOADER, ELASTIC_INIT_LOADER
        from prime_rl.inference.sglang.protocol import APPLY_LOADER, INITIALIZE_LOADER
        from prime_rl.inference.sglang.scheduler import (
            _certify_tensor,
            _policy_tensor_request,
            _vote_policy_load,
        )

        os.environ["PV_SGL_TP"] = "2"
        sys.modules["sglang.srt.runtime_context"] = SimpleNamespace(
            get_serving=lambda: SimpleNamespace(weight_version="21")
        )
        updater = SimpleNamespace(tp_cpu_group=dist.group.WORLD)
        loaders = (INITIALIZE_LOADER, APPLY_LOADER, ELASTIC_INIT_LOADER, ELASTIC_APPLY_LOADER)
        for index, (load_format, refused) in enumerate(product(loaders, (True, False)), start=1):
            flushes = []

            def native_load(runner, named_tensors, load_format):
                if refused and rank == 1:
                    raise RuntimeError("incomplete parameter coverage")
                return True, "Success"

            def native_scheduler(updater, request):
                ok, message = _vote_policy_load(native_load, None, [], request.load_format)
                if ok:
                    # Model the success-only native branch, including a collective flush.
                    dist.barrier(group=updater.tp_cpu_group)
                    flushes.append(request.rid)
                dist.barrier(group=updater.tp_cpu_group)
                return SimpleNamespace(success=ok, message=message)

            request = SimpleNamespace(rid=UUID(int=index).hex, load_format=load_format, weight_version="21")
            receipt = _certify_tensor(native_scheduler, updater, request)
            assert _policy_tensor_request.get() is None
            assert receipt.success == (not refused)
            assert receipt.message.endswith(certificate(request.rid))
            assert ("TP rank 1: RuntimeError: incomplete parameter coverage" in receipt.message) == refused
            assert flushes == ([] if refused else [request.rid])

        if rank == 0:
            # The nonleader exits immediately after its last vote. An old successful
            # reply cannot complete the next operation for the lost process.
            with pytest.raises(RuntimeError):
                certify(
                    SimpleNamespace(success=True, message="ok"),
                    dist.group.WORLD,
                    SimpleNamespace(rid="c" * 32, weight_version="22"),
                    tp_size=2,
                    local_version="22",
                )
        (root / f"rank-{rank}.json").write_text(json.dumps(records))
    finally:
        dist.destroy_process_group()


def test_tp_leader_refuses_nonleader_failure_version_mismatch_and_old_ack(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Requires the native TP CPU collective")
    torch.multiprocessing.spawn(_scheduler, args=(str(tmp_path),), nprocs=2)
    received = json.loads((tmp_path / "rank-0.json").read_text())
    assert received == {
        "all_loaded": [True, "ok"],
        "flush_refused": [False, "TP rank 1: KV flush failed"],
        "wrong_version": [False, "TP rank 1: scheduler did not install the requested weight version"],
        "late_ack": [False, "TP rank 1: completed a different weight operation"],
    }


@pytest.mark.parametrize("reply", ["unsigned", "stale", "wrong_version", "current", "versioned"])
def test_managed_disk_load_accepts_only_its_own_rank_certificate(monkeypatch, reply):
    from prime_rl.inference.sglang.runtime import NativeRuntime
    from prime_rl.inference.sglang.scheduler import certificate

    async def update(request):
        assert request.flush_cache is False
        receipt = certificate(request.rid)
        message = {
            "unsigned": "ok",
            "stale": certificate("0" * 32),
            "current": receipt,
            "wrong_version": f"{receipt} Weight version updated to stale.",
            "versioned": f"{receipt} Weight version updated to {request.weight_version}.",
        }[reply]
        return True, message, 0

    monkeypatch.setitem(
        sys.modules, "sglang.srt.managers.io_struct", SimpleNamespace(UpdateWeightFromDiskReqInput=SimpleNamespace)
    )
    runtime = NativeRuntime(
        SimpleNamespace(tokenizer_manager=SimpleNamespace(update_weights_from_disk=update)), 2, managed=True
    )
    if reply in ("current", "versioned"):
        asyncio.run(runtime.load_weights("/verified", "21", flush_cache=False))
    else:
        with pytest.raises(RuntimeError, match="lacks the TP certificate for this operation"):
            asyncio.run(runtime.load_weights("/verified", "21", flush_cache=False))
