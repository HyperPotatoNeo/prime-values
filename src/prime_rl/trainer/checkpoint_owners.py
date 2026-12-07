"""Portable ordinary checkpoint owners; no allocation identity or lifecycle state.

The sidecar describes the existing DCP extra-state interface. It stores no tensor
or algorithm state and never substitutes an owner absent from normal construction.
"""

import json
from pathlib import Path

from prime_rl.configs.head_resume import HEAD_BACKEND_FIELD
from prime_rl.trainer.gradient_checkpoint import GRADIENT_CLIPPING_PATH

OWNER_FILE = "state-owners.json"
HEAD_BACKEND_PATH = ("training_config", HEAD_BACKEND_FIELD)
PARALLEL_GEOMETRY_PATH = ("training_config", "parallel_geometry")
OWNER_INVENTORY_PATH = ("training_config", "portable_owner_inventory")
REQUIRED_CHECKPOINT_STATES = frozenset({"model", "optimizers", "scheduler", "progress"})
RESERVED_CHECKPOINT_STATES = REQUIRED_CHECKPOINT_STATES | {"optimizer_codec"}


def owner_entry(name, owner_type, schema_version):
    if type(schema_version) is not int or schema_version < 1:
        raise ValueError("State schema_version must be a positive integer")
    return {
        "name": name,
        "schema_version": schema_version,
        "implementation": f"{owner_type.__module__}.{owner_type.__qualname__}",
    }


def checkpoint_owner_names(paths):
    """The ordinary AppState encoding, including every extra owner name."""
    names = set()
    for parts in paths:
        if isinstance(parts, (list, tuple)) and tuple(parts) in (
            HEAD_BACKEND_PATH,
            PARALLEL_GEOMETRY_PATH,
            OWNER_INVENTORY_PATH,
            GRADIENT_CLIPPING_PATH,
        ):
            continue  # Optional committed config, outside the trainer-state owner namespace.
        if not isinstance(parts, (list, tuple)) or len(parts) < 2 or parts[0] != "app":
            raise ValueError("Ordinary checkpoint is not the supported AppState encoding")
        names.add(parts[1])
    if not REQUIRED_CHECKPOINT_STATES.issubset(names) or any(not isinstance(name, str) for name in names):
        raise ValueError("Ordinary checkpoint lacks complete model/optimizer/scheduler/progress state")
    return sorted(names - RESERVED_CHECKPOINT_STATES)


def read_committed_owner_inventory(reader, metadata):
    """Read the portable declaration from the DCP commit, if present."""
    if ".".join(OWNER_INVENTORY_PATH) not in metadata.state_dict_metadata:
        return None
    from torch.distributed.checkpoint import load

    namespace, key = OWNER_INVENTORY_PATH
    template = {namespace: {key: b""}}
    load(template, storage_reader=reader, no_dist=True)
    inventory = json.loads(template[namespace][key])
    if not isinstance(inventory, list):
        raise ValueError("Invalid committed portable checkpoint-owner inventory")
    return inventory


def owner_inventories_match(saved, expected):
    # JSON distinguishes the schema integer 1 from true and 1.0. Plain Python container equality does not.
    return isinstance(saved, list) and json.dumps(saved, sort_keys=True) == json.dumps(expected, sort_keys=True)


def validate_committed_owner_inventory(committed, expected):
    if committed is not None and not owner_inventories_match(committed, expected):
        raise ValueError("Portable checkpoint-owner inventory differs from the committed inventory")


def validate_portable_owner_file(path, reader, metadata, *, expected_inventory, committed_inventory=None):
    """Verify the portable writer's final sidecar against DCP without constructing a trainer or allocating its tensors."""
    import torch
    from torch.distributed.checkpoint import load
    from torch.distributed.checkpoint._nested_dict import unflatten_state_dict
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    from prime_rl.trainer.state import state_layout
    from prime_rl.utils.elastic_execution.storage import read_json

    header = read_json(Path(path) / OWNER_FILE)
    if (
        set(header) != {"schema_version", "inventory", "state_layouts"}
        or type(header["schema_version"]) is not int
        or header["schema_version"] != 1
        or not isinstance(metadata.planner_data, dict)
    ):
        raise ValueError("Invalid portable checkpoint-owner schema")
    owners = checkpoint_owner_names(metadata.planner_data.values())
    inventory = header["inventory"]
    if not isinstance(inventory, list) or [entry["name"] for entry in inventory] != owners:
        raise ValueError("Portable checkpoint-owner inventory disagrees with the DCP")
    for entry in inventory:
        if (
            set(entry) != {"name", "implementation", "schema_version"}
            or type(entry["schema_version"]) is not int
            or entry["schema_version"] < 1
            or not isinstance(entry["implementation"], str)
            or not entry["implementation"]
        ):
            raise ValueError("Invalid portable checkpoint-owner inventory")
    validate_committed_owner_inventory(committed_inventory, inventory)
    if not owner_inventories_match(inventory, expected_inventory):
        raise ValueError("Portable checkpoint-owner inventory differs from the configured trainer owners")
    paths = {
        key: parts[1:]
        for key, parts in metadata.planner_data.items()
        if len(parts) > 1 and parts[0] == "app" and parts[1] in owners
    }
    tensors, scalars = {}, {}
    for key in paths:
        entry = metadata.state_dict_metadata[key]
        if isinstance(entry, TensorStorageMetadata):
            tensors[key] = torch.empty(entry.size, dtype=entry.properties.dtype, device="meta")
        else:
            scalars[key] = None
    if scalars:
        load(scalars, storage_reader=reader, no_dist=True)
    states = unflatten_state_dict(tensors | scalars, paths)
    if header["state_layouts"] != {name: state_layout(state) for name, state in states.items()}:
        raise ValueError("Portable checkpoint-owner layouts disagree with the DCP")


def checkpoint_owner_plan(registry):
    """Describe supported owner leaves using the normal public DCP planner."""
    if not registry:
        return {}
    import torch
    from torch.distributed.checkpoint import DefaultSavePlanner

    def contains_tensor(value):
        if isinstance(value, torch.Tensor):
            return True
        if isinstance(value, (dict, list, tuple)):
            if isinstance(value, dict) and not value:
                raise ValueError("Checkpoint owner empty mapping has no DCP leaf; an explicit encoding is required")
            found = False
            for child in value.values() if isinstance(value, dict) else value:
                found = contains_tensor(child) or found
            return found
        if value is None or type(value) in (bool, int, float, str, bytes):
            return False
        raise ValueError(f"Unsupported checkpoint owner leaf requires an explicit adapter: {type(value).__name__}")

    from prime_rl.trainer.state import planning_state, state_layout

    raw = {"app": {name: planning_state(state) for name, state in registry.items()}}
    contains_tensor(raw)

    state_layout(raw)
    planner = DefaultSavePlanner()
    planner.set_up_planner(raw, is_coordinator=True)
    plan = planner.create_local_plan()
    for item in plan.items:
        if item.tensor_data is None:
            value = raw
            for key in plan.planner_data[item.index.fqn]:
                value = value[key]
            if contains_tensor(value):
                raise ValueError(
                    "Checkpoint owner uses an opaque tensor container; a sharded owner encoding is required"
                )
    return {item.index.fqn: item for item in plan.items}


def validate_ordinary_owner_metadata(path, registry):
    """Reject nested legacy state that the normal owner template would ignore."""
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    reader = FileSystemReader(path)
    metadata = reader.read_metadata()
    if checkpoint_owner_names(metadata.planner_data.values()) != sorted(registry):
        raise ValueError("Ordinary checkpoint extras differ from the complete normal trainer owners")
    header = Path(path) / OWNER_FILE
    if header.exists() or ".".join(OWNER_INVENTORY_PATH) in metadata.state_dict_metadata:
        from prime_rl.utils.elastic_execution.storage import read_json

        saved = read_json(header)
        if saved.get("schema_version") != 1 or set(saved) != {"schema_version", "inventory", "state_layouts"}:
            raise ValueError("Unknown portable ordinary checkpoint-owner schema")
        registry.validate(saved["inventory"], saved["state_layouts"])
        validate_committed_owner_inventory(read_committed_owner_inventory(reader, metadata), registry.inventory())
    before = registry.layouts()
    # No optimizer template is constructed. The normal planner owns dictionary,
    # sequence and FQN flattening; no second checkpoint serializer is introduced.
    planned = checkpoint_owner_plan(registry)
    saved = {
        key
        for key, parts in metadata.planner_data.items()
        if len(parts) > 1 and parts[0] == "app" and parts[1] in registry
    }
    if set(planned) != saved:
        raise ValueError("Ordinary checkpoint nested owner inventory differs from normal construction")
    for name, item in planned.items():
        entry = metadata.state_dict_metadata[name]
        if isinstance(entry, TensorStorageMetadata):
            if (
                item.tensor_data is None
                or item.tensor_data.size != entry.size
                or item.tensor_data.properties.dtype != entry.properties.dtype
            ):
                raise ValueError("Ordinary checkpoint owner tensor layout/dtype differs from normal construction")
        elif item.tensor_data is not None:
            raise ValueError("Ordinary checkpoint owner scalar/tensor encoding differs from normal construction")
    return before


def _resident_reference(loss_config):
    reference_owner = getattr(loss_config, "resident_reference", None)
    return reference_owner() if reference_owner is not None else None


def configured_owner_inventory(loss_config):
    """Use the worker's registration rules without allocating resident models."""
    from prime_rl.trainer.rl.loss import setup_rl_loss_fn
    from prime_rl.trainer.state import StateRegistry

    registry = StateRegistry()
    setup_rl_loss_fn(loss_config, state_registry=registry)
    inventory = registry.inventory()
    if _resident_reference(loss_config) is not None:
        from prime_rl.trainer.rl.ema import EMAReference

        inventory.append(owner_entry("ema_reference", EMAReference, EMAReference.state_schema_version))
    return sorted(inventory, key=lambda entry: entry["name"])


def setup_resident_owners(loss_config, policy, reference_factory, *, declared=None, initialize_from_policy=True):
    """Construct the resident owners ordinary training builds for this loss, around the existing policy.

    Training and CPU checkpoint validation both build them here, by name. ``reference_factory``
    returns one more policy-shaped model in the caller's own placement and memory bound; it is
    called only for an owner that is built. A caller admitted against a resource declaration
    passes its resident models as ``declared``: any difference from what training builds is
    rejected before anything is allocated or restored.
    """
    ema_kl = _resident_reference(loss_config)
    built = [] if ema_kl is None else ["ema_reference"]
    if declared is not None and sorted(item["owner"] for item in declared) != built:
        raise ValueError(f"Declared resident owners differ from ordinary trainer construction {built}")
    if ema_kl is None:
        return {}
    from prime_rl.trainer.rl.ema import EMAReference

    return {
        "ema_reference": EMAReference(
            reference_factory(), policy, ema_kl.decay, initialize_from_policy=initialize_from_policy
        )
    }


def setup_training_owners(config, policy, reference_factory, *, restoring_from_checkpoint: bool = False, cp_ranks=None):
    if not config.dedicated_ema:
        return setup_resident_owners(config.loss, policy, reference_factory)
    from prime_rl.trainer.rl.ema_checkpoint import DedicatedEMAReference

    ema = _resident_reference(config.loss)
    if ema is None:
        raise ValueError("Dedicated EMA placement requires an active EMA loss")
    reference = DedicatedEMAReference(
        policy,
        ema.decay,
        timeout_seconds=config.dist_timeout_seconds,
        head_backend=config.model.lm_head_stats_backend or "torch",
        policy_cp=getattr(config.model, "cp", 1),
        **({"cp_ranks": cp_ranks} if cp_ranks is not None else {}),
        restoring_from_checkpoint=restoring_from_checkpoint,
    )
    return {"ema_reference": reference}


def load_checkpoint_owners(path, loss_config, existing_states):
    from prime_rl.trainer.rl.loss import setup_rl_loss_fn
    from prime_rl.trainer.state import StateRegistry
    from prime_rl.utils.elastic_execution.storage import read_json

    header = read_json(Path(path) / OWNER_FILE)
    if type(header.get("schema_version")) is not int or header["schema_version"] != 1:
        raise ValueError("Unknown portable checkpoint-owner schema")
    if set(header) != {"schema_version", "inventory", "state_layouts"}:
        raise ValueError("Portable checkpoint owners contain unsupported metadata")
    registry = StateRegistry()
    for name, state in existing_states.items():
        registry.register(name, state)
    loss_fn = setup_rl_loss_fn(loss_config, state_registry=registry)
    registry.validate(header["inventory"], header["state_layouts"])
    return loss_fn, registry


def save_checkpoint_owners(path, registry):
    from prime_rl.utils.elastic_execution.storage import atomic_json

    atomic_json(
        Path(path) / OWNER_FILE,
        {"schema_version": 1, "inventory": registry.inventory(), "state_layouts": registry.layouts()},
        immutable=True,
    )
