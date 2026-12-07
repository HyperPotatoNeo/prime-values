"""No-update optimizer snapshots using public optimizer and DCP interfaces.

Native parameter IDs bind ordered groups, exactly as Optimizer.load_state_dict.
Tensor templates describe their relation to parameters rather than guessing names
or initializing optimizer state with a training step.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

import torch
from torch.distributed.checkpoint import DefaultLoadPlanner, FileSystemReader, load
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.checkpoint.state_dict import get_model_state_dict
from torch.distributed.tensor import DTensor

_HEADER = "optimizer_codec"


def has_lazy_adam_state(path, metadata, optimizers):
    """An ordinary Adam checkpoint may contain moments for only part of a group."""
    if (
        not optimizers
        or not isinstance(metadata.planner_data, dict)
        or not all(isinstance(opt, (torch.optim.Adam, torch.optim.AdamW)) for opt in optimizers)
    ):
        return False
    saved = set()
    group_members = {}
    for name, parts in metadata.planner_data.items():
        if len(parts) > 3 and tuple(parts[:3]) == ("app", "optimizers", "state"):
            saved.add(parts[3])
        if len(parts) == 5 and tuple(parts[:3]) == ("app", "optimizers", "param_groups") and parts[4] == "params":
            group_members[name] = b""
    if not group_members:
        return False  # Foreign planner: retain PyTorch's native template.
    # The saved group lists specify canonical FQNs, including tied parameters.
    # Only these small lists are needed to choose the loader, once on resume.
    load(group_members, checkpoint_id=path, planner=DefaultLoadPlanner(flatten_state_dict=False), no_dist=True)
    members = {name for group in group_members.values() for name in group}
    # A parameter frozen since the checkpoint can still own valid moments.
    frozen = any(not p.requires_grad for opt in optimizers for group in opt.param_groups for p in group["params"])
    return saved != members or frozen


def _validate_adam_slots(state, groups, parameters):
    # Adam can omit an entire parameter until its first gradient. An initialized
    # parameter, however, needs its counter and every configured moment.
    for group in groups:
        moments = ["exp_avg", "exp_avg_sq"]
        if group.get("amsgrad"):
            moments.append("max_exp_avg_sq")
        for name in group["params"]:
            if name not in state:
                continue
            slots = state[name]
            counter = slots.get("step")
            if not isinstance(counter, torch.Tensor) or counter.numel() != 1:
                raise ValueError(f"Invalid Adam checkpoint counter for {name}")
            for moment in moments:
                value = slots.get(moment)
                if not isinstance(value, torch.Tensor) or value.shape != parameters[name].shape:
                    raise ValueError(f"Missing or incompatible Adam checkpoint {moment} for {name}")


def _dtype(name):
    value = getattr(torch, name.removeprefix("torch."), None)
    if not isinstance(value, torch.dtype):
        raise ValueError("Unknown optimizer checkpoint tensor dtype")
    return value


def _parameters(optimizers, groups):
    if len(optimizers) != len(groups):
        raise ValueError("Checkpoint optimizer count differs")
    maps = []
    for optimizer, saved in zip(optimizers, groups, strict=True):
        if len(optimizer.param_groups) != len(saved):
            raise ValueError("Checkpoint optimizer group count differs")
        mapping = {}
        for current, group in zip(optimizer.param_groups, saved, strict=True):
            if len(current["params"]) != len(group["params"]):
                raise ValueError("Checkpoint optimizer parameter-group order/size differs")
            mapping.update(zip(group["params"], current["params"], strict=True))
        maps.append(mapping)
    return maps


def _parameter_aliases(model):
    canonical = get_model_state_dict(model)
    aliases = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        if name in canonical:
            aliases.setdefault(id(parameter), set()).add(name)
    for name in canonical:
        try:
            parameter = model.get_parameter(name)
        except AttributeError:
            continue  # Model buffers have no optimizer parameter binding.
        aliases.setdefault(id(parameter), set()).add(name)
    return {key: sorted(value) for key, value in aliases.items()}


def _contains_tensor(value):
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(_contains_tensor(item) for item in value.values())
    return isinstance(value, (list, tuple)) and any(_contains_tensor(item) for item in value)


def _describe(value, parameter_id=None, parameter=None, field=None, *, group=None):
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise ValueError("Optimizer tensor needs an explicit checkpoint layout adapter")
        if (
            group is not None
            and parameter is not None
            and field != "step"
            and value.shape == parameter.shape
            and isinstance(value, DTensor) == isinstance(parameter, DTensor)
        ):
            if isinstance(value, DTensor) and (
                value.device_mesh != parameter.device_mesh or value.placements != parameter.placements
            ):
                raise ValueError("Optimizer tensor has an unsupported parameter placement")
            placement = "parameter"
        elif value.numel() == 1 and not isinstance(value, DTensor):
            follows_parameter = group is not None and (field != "step" or group.get("fused") or group.get("capturable"))
            placement = "scalar_parameter_device" if follows_parameter or value.device.type != "cpu" else "cpu"
            if placement != "cpu" and (parameter is None or value.device.type != parameter.device.type):
                raise ValueError("Optimizer scalar has an unsupported device")
        else:
            raise ValueError("Optimizer tensor needs an explicit checkpoint layout adapter")
        return {
            "kind": "tensor",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "placement": placement,
            "parameter": parameter_id,
        }
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Optimizer state field keys must be strings")
        return {
            "kind": "dict",
            "items": {key: _describe(item, parameter_id, parameter, key, group=group) for key, item in value.items()},
        }
    if isinstance(value, (list, tuple)):
        if isinstance(value, tuple) and _contains_tensor(value):
            raise ValueError(
                "Optimizer tensor tuple is an opaque DCP value; an explicit checkpoint adapter is required"
            )
        return {
            "kind": "list" if isinstance(value, list) else "tuple",
            "items": [_describe(item, parameter_id, parameter, group=group) for item in value],
        }
    if value is None or type(value) in (bool, int, float, str):
        return {"kind": "value", "value": value}
    raise ValueError("Optimizer state has an unsupported checkpoint value")


def _template(node, parameters):
    kind = node["kind"]
    if kind == "tensor":
        parameter = parameters.get(node["parameter"])
        dtype = _dtype(node["dtype"])
        if node["placement"] == "parameter":
            if parameter is None or list(parameter.shape) != node["shape"]:
                raise ValueError("Optimizer checkpoint parameter geometry differs")
            return torch.empty_like(parameter, dtype=dtype)
        device = "cpu" if node["placement"] == "cpu" else parameter.device
        return torch.empty(node["shape"], dtype=dtype, device=device)
    if kind == "dict":
        return {key: _template(value, parameters) for key, value in node["items"].items()}
    if kind in ("list", "tuple"):
        values = [_template(value, parameters) for value in node["items"]]
        if kind == "tuple" and _contains_tensor(values):
            raise ValueError(
                "Optimizer tensor tuple is an opaque DCP value; an explicit checkpoint adapter is required"
            )
        return values if kind == "list" else tuple(values)
    if kind == "value":
        return node["value"]
    raise ValueError("Unsupported optimizer checkpoint layout schema")


def _validate_casts(state, parameters, *, offloaded=False):
    """Check the optimizer's update dtype and its resident device or offloaded CPU backing."""
    groups = {key: group for group in state["param_groups"] for key in group["params"]}

    def check(value, parameter, group, key=None):
        if isinstance(value, torch.Tensor):
            if key == "step":
                dtype = torch.float32 if group.get("fused") or group.get("capturable") else value.dtype
                device = parameter.device if group.get("fused") or group.get("capturable") else value.device
            else:
                dtype = parameter.dtype if parameter.is_floating_point() else value.dtype
                device = parameter.device
            if offloaded:
                storage = value.to_local() if isinstance(value, DTensor) else value
                device_matches = storage.device.type == "cpu"
            else:
                device_matches = device == value.device
            if dtype != value.dtype or not device_matches:
                raise ValueError("Public optimizer loading would change saved state precision/device")
        elif isinstance(value, dict):
            for child_key, child in value.items():
                check(child, parameter, group, child_key)
        elif isinstance(value, (list, tuple)):
            if isinstance(value, tuple) and _contains_tensor(value):
                raise ValueError(
                    "Optimizer tensor tuple is an opaque DCP value; an explicit checkpoint adapter is required"
                )
            for child in value:
                check(child, parameter, group)
        elif isinstance(value, Iterable):
            raise ValueError("Per-parameter iterable state cannot be preserved by public optimizer loading")

    for key, value in state["state"].items():
        if key not in parameters:
            raise ValueError("Optimizer checkpoint state is not owned by a parameter")
        check(value, parameters[key], groups[key])


def _public_state(optimizer):
    state = optimizer.state_dict()
    if not isinstance(state, dict) or set(state) != {"state", "param_groups"}:
        raise ValueError("Optimizer top-level state requires an explicit checkpoint adapter")
    return state


def snapshot(model, optimizers):
    aliases = _parameter_aliases(model)
    payload, schemas = {}, []
    for index, optimizer in enumerate(optimizers):
        state = _public_state(optimizer)
        state = {
            "state": {str(key): value for key, value in state["state"].items()},
            "param_groups": [
                {**group, "params": [str(key) for key in group["params"]]} for group in state["param_groups"]
            ],
        }
        parameters = _parameters([optimizer], [state["param_groups"]])[0]
        _validate_casts(state, parameters)
        groups = {key: group for group in state["param_groups"] for key in group["params"]}
        tree = {
            "kind": "dict",
            "items": {
                "state": {
                    "kind": "dict",
                    "items": {
                        key: _describe(value, key, parameters[key], group=groups[key])
                        for key, value in state["state"].items()
                    },
                },
                "param_groups": {
                    "kind": "list",
                    "items": [
                        _describe(
                            group, next(iter(group["params"]), None), parameters.get(next(iter(group["params"]), None))
                        )
                        for group in state["param_groups"]
                    ],
                },
            },
        }
        schemas.append(
            {
                "tree": tree,
                "groups": state["param_groups"],
                "parameters": {
                    key: {
                        "shape": list(parameter.shape),
                        "dtype": str(parameter.dtype),
                        "requires_grad": parameter.requires_grad,
                        "canonical_names": aliases[id(parameter)],
                    }
                    for key, parameter in parameters.items()
                },
            }
        )
        payload[str(index)] = state
    # Groups in the descriptor need IDs only; tensor/group values live in tree.
    for schema in schemas:
        schema["groups"] = [{"params": group["params"]} for group in schema["groups"]]
    header = json.dumps({"schema_version": 1, "optimizers": schemas}, allow_nan=False, sort_keys=True).encode()
    return payload, header


def _metadata_tree(
    metadata, prefix, parameters=None, *, full_tensors=False, groups=(), byte_values=None, offloads=None
):
    """Read the legacy public DCP structure without initializing an optimizer."""
    result = {}
    for name, path in metadata.planner_data.items():
        path = tuple(path)
        if path[: len(prefix)] != prefix:
            continue
        relative = path[len(prefix) :]
        item = metadata.state_dict_metadata[name]
        target = result
        for index, key in enumerate(relative[:-1]):
            next_key = relative[index + 1]
            if isinstance(target, list):
                while len(target) <= key:
                    target.append(None)
                if target[key] is None:
                    target[key] = [] if isinstance(next_key, int) else {}
            else:
                target.setdefault(key, [] if isinstance(next_key, int) else {})
            target = target[key]
        value = (byte_values or {}).get(name, b"")
        if isinstance(item, TensorStorageMetadata):
            if item.properties.layout != torch.strided:
                raise ValueError("Optimizer tensor needs an explicit checkpoint layout adapter")
            parameter = None if parameters is None else parameters.get(relative[0])
            offload = offloads.get(relative[0]) if offloads else None
            if full_tensors:
                value = torch.empty(item.size, dtype=item.properties.dtype, device="cpu")
            elif offload is not None:
                if relative[-1] != "step" and item.size == parameter.shape:
                    value = offload.empty_checkpoint_moment(parameter, item.properties.dtype)
                elif item.size.numel() == 1:
                    value = torch.empty(
                        item.size, dtype=item.properties.dtype, device="cpu", pin_memory=offload.pin_memory
                    )
                else:
                    raise ValueError("Invalid offloaded Adam checkpoint tensor geometry")
            elif parameter is not None and relative[-1] == "step" and item.size.numel() == 1:
                group = next(group for group in groups if relative[0] in group["params"])
                device = parameter.device if group.get("fused") or group.get("capturable") else "cpu"
                value = torch.empty(item.size, dtype=item.properties.dtype, device=device)
            elif parameter is not None and list(item.size) == list(parameter.shape):
                value = torch.empty_like(parameter, dtype=item.properties.dtype)
            elif item.size.numel() == 1:
                value = torch.empty(item.size, dtype=item.properties.dtype, device="cpu")
            else:
                raise ValueError("Legacy optimizer tensor needs an explicit checkpoint layout adapter")
        key = relative[-1]
        if isinstance(target, list):
            while len(target) <= key:
                target.append(None)
            target[key] = value
        else:
            target[key] = value
    return result


class OptimizerCheckpoint:
    def __init__(self, optimizers, payload, header=None, *, offloads=None):
        self.optimizers, self.payload, self.header = optimizers, payload, header
        self.offloads = offloads or {}
        self.loaded = False

    @classmethod
    def read(cls, path, model, optimizers, *, metadata=None, offloads=None, process_group=None, storage_reader=None):
        for optimizer in optimizers:
            _public_state(optimizer)
        aliases = _parameter_aliases(model) if optimizers else {}
        source = {"storage_reader": storage_reader} if storage_reader is not None else {"checkpoint_id": path}
        if metadata is None:
            metadata = (storage_reader if storage_reader is not None else FileSystemReader(path)).read_metadata()
        if any(tuple(value) == ("app", _HEADER) for value in metadata.planner_data.values()):
            if offloads:
                raise ValueError("Managed optimizer checkpoint codec requires parameter-resident optimizer state")
            request = {"app": {_HEADER: b""}}
            load(request, process_group=process_group, **source)
            header = request["app"][_HEADER]
            schema = json.loads(header)
            if schema.get("schema_version") != 1:
                raise ValueError("Unsupported optimizer checkpoint encoding")
            groups = [entry["groups"] for entry in schema["optimizers"]]
            mappings = _parameters(optimizers, groups) if optimizers else []
            payload = {}
            for index, (entry, parameters) in enumerate(zip(schema["optimizers"], mappings, strict=bool(optimizers))):
                for key, parameter in parameters.items():
                    expected = {
                        "shape": list(parameter.shape),
                        "dtype": str(parameter.dtype),
                        "requires_grad": parameter.requires_grad,
                        "canonical_names": aliases.get(id(parameter)),
                    }
                    if expected != entry["parameters"].get(key):
                        raise ValueError("Checkpoint optimizer parameter order/geometry differs")
                state = _template(entry["tree"], parameters)
                if isinstance(optimizers[index], (torch.optim.Adam, torch.optim.AdamW)):
                    _validate_adam_slots(state["state"], state["param_groups"], parameters)
                _validate_casts(state, parameters)
                payload[str(index)] = state
            return cls(optimizers, payload, header)
        groups = _metadata_tree(metadata, ("app", "optimizers", "param_groups"))
        # Prefix ends at a list; metadata tree starts with its integer indices.
        groups = [groups[index] for index in range(len(groups))]
        request = {"app": {"optimizers": {"param_groups": groups}}}
        load(request, process_group=process_group, **source)
        groups = request["app"]["optimizers"]["param_groups"]
        lengths = [len(optimizer.param_groups) for optimizer in optimizers]
        if sum(lengths) != len(groups) and optimizers:
            raise ValueError("Legacy checkpoint optimizer group inventory differs")
        mappings, offset = [], 0
        for optimizer, count in zip(optimizers, lengths, strict=True):
            mappings.extend(_parameters([optimizer], [groups[offset : offset + count]]))
            offset += count
        parameters = {key: parameter for mapping in mappings for key, parameter in mapping.items()}
        if any(name not in aliases.get(id(parameter), []) for name, parameter in parameters.items()):
            raise ValueError("Legacy optimizer FQN does not match its current parameter group position")
        prefix = ("app", "optimizers", "state")
        byte_values = (
            {
                name: b""
                for name, field in metadata.planner_data.items()
                if tuple(field[: len(prefix)]) == prefix
                and not isinstance(metadata.state_dict_metadata[name], TensorStorageMetadata)
            }
            if optimizers
            else {}
        )
        if byte_values:
            # Exact flattened FQNs preserve DCP's saved list traversal. Removing
            # tensor siblings would turn [tensor, 17] into an opaque byte list.
            load(
                byte_values,
                **source,
                process_group=process_group,
                planner=DefaultLoadPlanner(flatten_state_dict=False, flatten_sharded_tensors=False),
            )
        offloads = offloads or {}
        offloaded_parameters = {
            key: offloads[optimizer]
            for optimizer, mapping in zip(optimizers, mappings, strict=True)
            if optimizer in offloads
            for key in mapping
        }
        state = (
            _metadata_tree(
                metadata, prefix, parameters, groups=groups, byte_values=byte_values, offloads=offloaded_parameters
            )
            if optimizers
            else {}
        )
        if unknown := state.keys() - parameters.keys():
            raise ValueError(f"Checkpoint optimizer state has no parameter group: {sorted(unknown)}")
        payload = {"state": state, "param_groups": groups}
        for optimizer, mapping in zip(optimizers, mappings, strict=True):
            subset = {
                "state": {key: value for key, value in state.items() if key in mapping},
                "param_groups": [g for g in groups if set(g["params"]) <= set(mapping)],
            }
            if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
                _validate_adam_slots(subset["state"], subset["param_groups"], mapping)
            _validate_casts(subset, mapping, offloaded=optimizer in offloads)
        return cls(optimizers, payload, offloads=offloads)

    def state_dict(self):
        if not self.loaded:
            return self.payload
        states = []
        old_groups = (
            [self.payload[str(i)]["param_groups"] for i in range(len(self.optimizers))]
            if self.header is not None
            else []
        )
        offset = 0
        for index, optimizer in enumerate(self.optimizers):
            current = _public_state(optimizer)
            groups = (
                old_groups[index]
                if self.header is not None
                else self.payload["param_groups"][offset : offset + len(current["param_groups"])]
            )
            rename = {
                key: saved
                for group, old in zip(current["param_groups"], groups, strict=True)
                for key, saved in zip(group["params"], old["params"], strict=True)
            }
            states.append(
                {
                    "state": {rename[key]: value for key, value in current["state"].items()},
                    "param_groups": [
                        {**group, "params": [rename[key] for key in group["params"]]}
                        for group in current["param_groups"]
                    ],
                }
            )
            offset += len(groups)
        if self.header is not None:
            return {str(i): value for i, value in enumerate(states)}
        return {
            "state": {key: value for state in states for key, value in state["state"].items()},
            "param_groups": [group for state in states for group in state["param_groups"]],
        }

    def apply(self, payload):
        if self.header is not None:
            states = [payload[str(index)] for index in range(len(self.optimizers))]
        else:
            states, offset = [], 0
            for optimizer in self.optimizers:
                count = len(optimizer.param_groups)
                groups = payload["param_groups"][offset : offset + count]
                keys = {key for group in groups for key in group["params"]}
                states.append(
                    {
                        "state": {key: value for key, value in payload["state"].items() if key in keys},
                        "param_groups": groups,
                    }
                )
                offset += count
        mappings = _parameters(self.optimizers, [state["param_groups"] for state in states])
        for optimizer, state, parameters in zip(self.optimizers, states, mappings, strict=True):
            _validate_casts(state, parameters, offloaded=optimizer in self.offloads)
        for optimizer, state, parameters in zip(self.optimizers, states, mappings, strict=True):
            if optimizer in self.offloads:
                self.offloads[optimizer].restore_offloaded_state(state, parameters)
            else:
                optimizer.load_state_dict(state)
        self.loaded = True
