"""Bind the effective DeepEP clipping threshold to an ordinary checkpoint."""

import json
from pathlib import Path

GRADIENT_CLIPPING_PATH = ("training_config", "gradient_clipping")
UNRECORDED_CLIPPING = object()


def encode_gradient_clipping(backend: str, max_norm: float | None) -> bytes:
    return json.dumps({"backend": backend, "max_norm": max_norm}).encode()


def check_gradient_clipping_record(record, backend: str, max_norm: float | None, path: Path) -> None:
    if record is UNRECORDED_CLIPPING:
        if backend == "deepep" and max_norm is not None:
            raise ValueError(
                f"Checkpoint {path} has no saved DeepEP clipping threshold. "
                "Older DeepEP checkpoints used disabled clipping. Set optim.max_norm=None "
                "(null in a JSON configuration) to resume, or start a fresh run to enable clipping."
            )
        return
    if not isinstance(record, bytes) or len(record) > 128:
        raise ValueError(f"Invalid gradient clipping record at {path}")
    try:
        saved = json.loads(record)
    except ValueError as error:
        raise ValueError(f"Invalid gradient clipping record at {path}") from error
    if (
        not isinstance(saved, dict)
        or saved.keys() != {"backend", "max_norm"}
        or saved["backend"] not in ("torch", "deepep")
    ):
        raise ValueError(f"Invalid gradient clipping record at {path}")
    threshold = saved["max_norm"]
    if threshold is not None and (type(threshold) not in (int, float) or not threshold >= 0):
        raise ValueError(f"Invalid gradient clipping threshold at {path}")
    if "deepep" in (backend, saved["backend"]) and threshold != max_norm:
        raise ValueError(f"Checkpoint {path} used optim.max_norm={threshold!r}. Set that threshold to resume.")


def read_checkpoint_gradient_clipping(reader, metadata):
    from torch.distributed.checkpoint import load

    if ".".join(GRADIENT_CLIPPING_PATH) in metadata.state_dict_metadata:
        namespace, key = GRADIENT_CLIPPING_PATH
        state = {namespace: {key: b""}}
        load(state, storage_reader=reader, no_dist=True)
        return state[namespace][key]
    return UNRECORDED_CLIPPING


def check_checkpoint_gradient_clipping(
    path: Path, backend: str, max_norm: float | None, *, reader=None, metadata=None
) -> None:
    """Read only the committed clipping field of the selected DCP checkpoint."""
    from torch.distributed.checkpoint import FileSystemReader

    reader = reader if reader is not None else FileSystemReader(path)
    metadata = metadata if metadata is not None else reader.read_metadata()
    check_gradient_clipping_record(read_checkpoint_gradient_clipping(reader, metadata), backend, max_norm, path)
