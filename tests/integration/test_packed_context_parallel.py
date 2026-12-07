"""Packed CP correctness with the actual Hopper training kernels, FSDP and AdamW."""

import importlib.metadata
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from prime_rl.utils.sequence import VALIDATED_FA4_VERSION

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.mark.parametrize(
    "probe,args",
    [
        ("packed_cp_probe.py", ["--sft"]),
        ("packed_cp_probe.py", ["--attention", "flash_attention_4"]),
        ("packed_cp_moe_probe.py", []),
    ],
)
def test_packed_context_parallel_on_hopper(tmp_path, probe, args):
    if torch.cuda.device_count() < 2 or any(torch.cuda.get_device_capability(i) != (9, 0) for i in (0, 1)):
        pytest.skip("requires two Hopper GPUs")
    if "flash_attention_4" in args:
        try:
            version = importlib.metadata.version("flash-attn-4")
        except importlib.metadata.PackageNotFoundError:
            pytest.skip("optional flash-attn-4 extra is not installed")
        if version != VALIDATED_FA4_VERSION:
            pytest.skip(f"requires flash-attn-4 {VALIDATED_FA4_VERSION}")
    script = Path(__file__).with_name(probe)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(script),
            str(tmp_path),
            *args,
        ],
        check=True,
        timeout=600,
    )


def test_packed_gdn_matches_separate_sequences_and_bf16_convolution():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires a CUDA GPU with BF16 support")
    # The production GDN patch modifies Transformers classes for the lifetime of its process.
    subprocess.run([sys.executable, str(Path(__file__).with_name("packed_gdn_probe.py"))], check=True, timeout=600)
