# Copyright 2026 the HuggingFace Team and The Allen Institute for Artificial Intelligence.
# SPDX-License-Identifier: Apache-2.0
"""Olmicro checkpoint configuration, adapted from allenai/olmicro at 7bb974d."""

import math
import shutil
from copy import copy
from pathlib import Path

from huggingface_hub.dataclasses import strict
from transformers import AutoConfig
from transformers.models.olmo_hybrid.configuration_olmo_hybrid import OlmoHybridConfig
from transformers.utils import logging
from transformers.utils.hub import cached_file


@strict
class OlmicroConfig(OlmoHybridConfig):
    model_type = "olmicro"
    hidden_size: int = 640
    intermediate_size: int = 5120
    num_hidden_layers: int = 10
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 8192
    embed_scale: float | None = None
    embedding_norm_eps: float = 1e-6
    use_attention_gate: bool = True
    use_head_qk_norm: bool = True

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if i % 5 == 4 else "linear_attention" for i in range(self.num_hidden_layers)
            ]
            if "full_attention" not in self.layer_types:
                self.layer_types[-1] = "full_attention"
        if self.embed_scale is None:
            self.embed_scale = math.sqrt(self.hidden_size)
        if self.linear_key_head_dim is None:
            self.linear_key_head_dim = self.head_dim
        super().__post_init__(**kwargs)

    def save_pretrained(self, save_directory, push_to_hub=False, **kwargs):
        # The release's auto_map points to two sibling source files. Preserve those
        # files without executing them so standalone HF can load an exported policy.
        if getattr(self, "auto_map", None):
            filenames = ("configuration_olmicro.py", "modeling_olmicro.py")
            sources = []
            for filename in filenames:
                source = None
                if self.name_or_path:
                    source = cached_file(
                        self.name_or_path,
                        filename,
                        revision=getattr(self, "_commit_hash", None),
                        _raise_exceptions_for_missing_entries=False,
                        _raise_exceptions_for_connection_errors=False,
                        _raise_exceptions_for_gated_repo=False,
                    )
                if source is None:
                    logging.get_logger(__name__).warning(
                        f"Missing Olmicro source file {filename}. Saving a native checkpoint without auto_map."
                    )
                    native = copy(self)
                    del native.auto_map
                    return native.save_pretrained(save_directory, push_to_hub=push_to_hub, **kwargs)
                sources.append(Path(source))
            directory = Path(save_directory)
            directory.mkdir(parents=True, exist_ok=True)
            for filename, source in zip(filenames, sources, strict=True):
                destination = directory / filename
                if source.resolve() != destination.resolve():
                    shutil.copyfile(source, destination)
        return super().save_pretrained(save_directory, push_to_hub=push_to_hub, **kwargs)

    def convert_rope_params_to_dict(self, **kwargs):
        # Released checkpoints store rope_theta=null. Both mixers use NoPE.
        return kwargs


def register_olmicro_config() -> None:
    AutoConfig.register(OlmicroConfig.model_type, OlmicroConfig, exist_ok=True)
