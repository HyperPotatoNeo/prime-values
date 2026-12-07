"""Importing the flash-attention layer classes never imports flash_attn.cute (CPU only, no kernels)."""

import subprocess
import sys

CODE = """
import sys

class FailOnCute:
    # flash_attn.cute loads CUDA libraries on import; any attempt is a regression.
    def find_spec(self, name, path=None, target=None):
        if name == "flash_attn.cute" or name.startswith("flash_attn.cute."):
            raise OSError("libcuda.so.1: cannot open shared object file")

sys.meta_path.insert(0, FailOnCute())

from prime_rl.trainer.models.afmoe.modeling_afmoe import AfmoeFlashAttention
from prime_rl.trainer.models.layers.attn import FlashAttention
from prime_rl.trainer.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedFlashAttention
"""


def test_importing_flash_attention_classes_does_not_import_flash_attn_cute():
    subprocess.run([sys.executable, "-c", CODE], check=True)
