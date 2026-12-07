# NCCL weight transfer on real GPUs: each process runs exactly one qualified libnccl, the checkpoint-format sender
# delivers bit-identical mixed-dtype tensors to every receiver over two updates, and every process exits in time.
import ctypes
import functools
import logging
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
import types

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="NCCL override and /proc/self/maps are Linux-only"),
]

TIMEOUT = 120
UPDATES = 2
BUDGET = 4096  # bytes: layers span several buckets and many tensors exceed the budget alone
QUALIFIED_NCCL = 23203  # NCCL 2.32.3, the Linux override in pyproject.toml


def nccl_runtime() -> tuple[int, list[str]]:
    """The NCCL version this process really runs, and every distinct libnccl object mapped into it."""
    version = ctypes.c_int()
    assert ctypes.CDLL("libnccl.so.2").ncclGetVersion(ctypes.byref(version)) == 0
    mapped = set()
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and os.path.basename(fields[5].rstrip()).startswith("libnccl.so"):
                mapped.add(f"{fields[5].rstrip()} dev={fields[3]} inode={fields[4]}")
    return version.value, sorted(mapped)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_process_maps_one_qualified_nccl():
    from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary

    assert "nccl" not in os.environ.get("LD_PRELOAD", ""), "qualified runs must not preload NCCL"
    torch.cuda.init()
    # torch.cuda.nccl.version() may report the compile-time version; ask the loaded library instead.
    library_version = NCCLLibrary().ncclGetRawVersion()
    runtime_version, mapped = nccl_runtime()
    assert library_version == runtime_version == QUALIFIED_NCCL, (library_version, runtime_version, mapped)
    assert len(mapped) == 1, mapped


def _same(a, b):
    a, b = a.detach().cpu(), b.detach().cpu()
    return (a.dtype, a.shape) == (b.dtype, b.shape) and torch.equal(
        a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
    )


def _tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    model.model.norm.float()  # mixed dtypes on the wire: bf16 weights, an fp32 norm and an int64 buffer
    model.model.register_buffer("probe_ids", torch.arange(7))
    return model


def _next_policy(model):
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.neg_()  # exact in every dtype, so CPU and GPU agree bit for bit


def _checkpoint_format(model):
    """What the checkpoint-format sender path must deliver, computed independently on CPU."""
    from prime_rl.trainer.conversion_utils import get_max_layer_num
    from prime_rl.trainer.rl.broadcast.nccl import filter_state_dict_by_layers, preprocess_layer_checkpoint
    from prime_rl.utils.vlm import get_layer_prefix

    state_dict = model.state_dict()
    prefix = get_layer_prefix(model.config)
    expected = {}
    for layer_id, layer in filter_state_dict_by_layers(state_dict, get_max_layer_num(state_dict, prefix), prefix):
        expected.update(preprocess_layer_checkpoint(model, layer, layer_id))
    return expected


def _transfer(rank, world_size, port):
    import prime_rl.inference.vllm.worker.nccl as receiver_mod
    import prime_rl.trainer.rl.broadcast.nccl as sender_mod
    from prime_rl.utils import nccl as wire

    bucketed = functools.partial(wire.iter_tensor_buckets, max_bytes=BUDGET)
    sender_mod.iter_tensor_buckets = receiver_mod.iter_tensor_buckets = bucketed
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    wire.disable_nccl_p2p_if_unavailable()
    communicator = wire.create_nccl_communicator("127.0.0.1", port, rank, world_size, device, TIMEOUT)
    model = _tiny_model()
    checked = 0
    if rank == 0:
        sender = sender_mod.NCCLWeightBroadcastSender.__new__(sender_mod.NCCLWeightBroadcastSender)
        sender.logger, sender.world = logging.getLogger(__name__), types.SimpleNamespace(is_master=True)
        sender.dtype, sender.quantize_in_weight_transfer, sender.communicator = torch.bfloat16, False, communicator
        model.to(device)
        for step in range(UPDATES):
            sender.broadcast_weights(model, step)
            _next_policy(model)  # in-place update right after enqueueing: ordered by the current stream
        torch.cuda.synchronize(device)  # test teardown only: let sends finish before aborting the communicator
    else:
        receiver = receiver_mod.NCCLWeightBroadcastReceiver.__new__(receiver_mod.NCCLWeightBroadcastReceiver)
        receiver.communicator = communicator
        for _ in range(UPDATES):
            expected = _checkpoint_format(model)
            received = [(key, tensor.cpu()) for key, tensor in receiver.receive_state_dict()]
            assert sorted(key for key, _ in received) == sorted(expected), "keys missing or repeated"
            for key, tensor in received:
                assert _same(tensor, expected[key]), key
            checked += len(received)
            _next_policy(model)
    report = (checked, communicator.nccl_version, *nccl_runtime())
    communicator.destroy()
    return report


def _worker(rank, world_size, port, results):
    try:
        results.put((rank, _transfer(rank, world_size, port)))
    except BaseException:
        results.put((rank, traceback.format_exc()))
        raise


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2+ GPUs")
def test_checkpoint_transfer_is_bit_exact_and_tears_down(free_port):
    assert "nccl" not in os.environ.get("LD_PRELOAD", ""), "qualified runs must not preload NCCL"
    world_size = min(torch.cuda.device_count(), 4)
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    processes = [ctx.Process(target=_worker, args=(rank, world_size, free_port, results)) for rank in range(world_size)]
    for process in processes:
        process.start()
    deadline = time.monotonic() + TIMEOUT + 60
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    hung = [rank for rank, process in enumerate(processes) if process.is_alive()]
    for process in processes:
        if process.is_alive():
            process.kill()
            process.join()
    reports = {}
    while True:
        try:
            rank, report = results.get(timeout=1)
        except queue.Empty:
            break
        reports[rank] = report
    assert not hung, f"ranks {hung} did not exit within the bound: {reports}"
    assert [process.exitcode for process in processes] == [0] * world_size, reports
    for rank in range(world_size):
        checked, communicator_version, runtime_version, mapped = reports[rank]
        assert communicator_version == runtime_version == QUALIFIED_NCCL, (rank, reports[rank])
        assert len(mapped) == 1, (rank, mapped)
        assert rank == 0 or checked > 0, (rank, reports[rank])
