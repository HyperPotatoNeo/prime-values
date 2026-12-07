"""A correctly hashed file is still incomplete when it omits a resident weight or packed slice."""

import asyncio
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from prime_rl.inference.sglang.weight_coverage import PolicyError, checked_file_load, verified_file_loads  # noqa: E402


class PackedParameter(torch.nn.Parameter):
    @property
    def weight_loader(self):
        return self._weight_loader


class Qwen3_5ForConditionalGeneration(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Module()
        self.layer.qkv_proj = torch.nn.Module()
        self.layer.qkv_proj.weight = PackedParameter(torch.zeros(3, dtype=torch.bfloat16), requires_grad=False)
        self.layer.qkv_proj.weight._weight_loader = lambda param, value, rank: param[rank].copy_(value)
        self.layer.norm = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)

    def load_weights(self, weights):
        loaded = set()
        for name, value in weights:
            if name == "layer.norm":
                self.layer.norm.copy_(value)
                loaded.add(name)
            else:
                rank = {"q_proj": 0, "k_proj": 1, "v_proj": 2}[name.split(".")[1]]
                param = self.layer.qkv_proj.weight
                param.weight_loader(param, value, rank)
                # SGLang returns the resident name even when only one of the three parts was supplied.
                loaded.add("layer.qkv_proj.weight")
        return loaded


@pytest.mark.parametrize("missing", [None, "layer.norm", "layer.v_proj.weight"])
def test_single_pass_on_warmed_model_requires_every_resident_weight_and_fused_shard(monkeypatch, missing):
    monkeypatch.setenv("PV_SGL_TP", "2")
    monkeypatch.setitem(
        sys.modules, "sglang.srt.runtime_context", SimpleNamespace(get_parallel=lambda: SimpleNamespace(tp_size=2))
    )
    model = Qwen3_5ForConditionalGeneration()
    rows = {
        "layer.q_proj.weight": torch.tensor(2),
        "layer.k_proj.weight": torch.tensor(3),
        "layer.v_proj.weight": torch.tensor(5),
        "layer.norm": torch.tensor(7),
    }
    calls = []

    def native(target, weights, device):
        calls.append(device)
        target.load_weights(weights)  # The stock file loader discards this return value.

    checked_file_load(native, model, iter(rows.items()), "cpu")
    expected = torch.tensor([2, 3, 5], dtype=torch.bfloat16)
    torch.testing.assert_close(model.layer.qkv_proj.weight, expected, rtol=0, atol=0)
    if missing is None:
        checked_file_load(native, model, iter(rows.items()), "cpu")
        assert verified_file_loads(model) == 2
    else:
        del rows[missing]
        with pytest.raises(PolicyError, match="did not cover" if missing == "layer.norm" else "missing shards"):
            checked_file_load(native, model, iter(rows.items()), "cpu")
        assert verified_file_loads(model) == 1
    assert calls == ["cpu", "cpu"] and "load_weights" not in vars(model)


@pytest.mark.parametrize(
    "change,reason", [("arch", "unsupported model"), ("tp", "TP size"), ("quantized", "quantized")]
)
def test_file_only_managed_startup_refuses_unsupported_native_model_before_loading(monkeypatch, change, reason):
    model = Qwen3_5ForConditionalGeneration()
    if change == "arch":
        model = torch.nn.Linear(1, 1)
    if change == "quantized":
        model.quant_config = object()
    monkeypatch.setenv("PV_SGL_TP", "2")
    runtime = SimpleNamespace(get_parallel=lambda: SimpleNamespace(tp_size=8 if change == "tp" else 2))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", runtime)
    with pytest.raises(PolicyError, match=reason):
        checked_file_load(lambda *args: pytest.fail("unsupported file worker loaded weights"), model, iter(()), "cpu")


@pytest.mark.parametrize(
    "before,after,same,valid", [(0, 1, True, False), (1, 1, True, False), (1, 2, False, False), (1, 2, True, True)]
)
def test_disk_reply_requires_new_coverage_of_the_same_verified_model(monkeypatch, before, after, same, valid):
    from prime_rl.inference.sglang import scheduler, weight_coverage

    model = Qwen3_5ForConditionalGeneration()
    runner = SimpleNamespace(model=model)
    updater = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner))
    monkeypatch.setattr(scheduler, "_certify_update", lambda result, *args: result)
    monkeypatch.setitem(weight_coverage._verified_file_loads, model, before)

    def native(*args):
        if not same:
            runner.model = Qwen3_5ForConditionalGeneration()
        monkeypatch.setitem(weight_coverage._verified_file_loads, runner.model, after)
        return SimpleNamespace(success=True, message="done")

    assert scheduler._certify_disk(native, updater, object()).success is valid


def test_native_disk_rollback_exception_votes_failure(monkeypatch):
    from prime_rl.inference.sglang.scheduler import _certify_disk, certificate

    monkeypatch.setenv("PV_SGL_TP", "1")
    monkeypatch.setitem(
        sys.modules, "sglang.srt.managers.io_struct", SimpleNamespace(UpdateWeightFromDiskReqOutput=SimpleNamespace)
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(get_serving=lambda: SimpleNamespace(weight_version="3")),
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    updater = SimpleNamespace(
        tp_cpu_group=None, tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=torch.nn.Module()))
    )
    request = SimpleNamespace(rid="a" * 32, weight_version="4")

    def rollback_raised(*args):
        raise PolicyError("missing V slice")

    reply = _certify_disk(rollback_raised, updater, request)
    assert reply.success is False
    assert "TP rank 0" in reply.message and "missing V slice" in reply.message
    assert reply.message.endswith(certificate(request.rid))


@pytest.mark.parametrize("reply", ["absent", "stale", "current"])
def test_file_only_label_requires_current_rank_quorum_receipt(monkeypatch, tmp_path, reply):
    from prime_rl.inference.sglang.runtime import NativeRuntime
    from prime_rl.inference.sglang.scheduler import label_receipt

    monkeypatch.setenv("PV_SGL_GROUP_FILE", str(tmp_path / "group.json"))
    monkeypatch.setitem(
        sys.modules, "sglang.srt.managers.io_struct", SimpleNamespace(UpdateWeightVersionReqInput=SimpleNamespace)
    )

    async def update(request):
        if reply != "absent":
            label_receipt().write_text(request.rid if reply == "current" else "stale")

    runtime = NativeRuntime(
        SimpleNamespace(tokenizer_manager=SimpleNamespace(update_weight_version=update)), 2, managed=True
    )
    if reply == "current":
        asyncio.run(runtime.label_weights("20"))
    else:
        with pytest.raises(RuntimeError, match="label reply lacks"):
            asyncio.run(runtime.label_weights("20"))
