"""Preconstruction resource requirements from ordinary trainer components.

Allocation planning consumes declarations from normal component owners. Missing
declarations are unknown memory requirements, never proof of zero resident state.
"""


def trainer_resource_requirements(config) -> dict:
    import json

    from prime_rl.configs.trainer import CustomLossConfig

    resident_models = []
    loss = config.loss
    declarations = []
    unknown = []
    component = loss
    if isinstance(loss, CustomLossConfig):
        from prime_rl.utils.utils import import_object

        component = import_object(loss.import_path)
    has_save = callable(getattr(component, "state_dict", None))
    has_load = callable(getattr(component, "load_state_dict", None))
    if has_save != has_load:
        raise ValueError("Custom trainer component has an incomplete state interface")
    descriptor = getattr(component, "resource_requirements", None)
    if descriptor is not None:
        if not isinstance(descriptor, dict):
            raise ValueError("Custom trainer resource_requirements must be a resolved JSON descriptor")
        descriptor = json.loads(json.dumps(descriptor, allow_nan=False))
        if isinstance(loss, CustomLossConfig):
            declaration = {"owner": "loss", "requirements": descriptor}
            # A static descriptor cannot say what its kwargs allocate, so a measured
            # fit holds only for the resolved kwargs the trainer was measured with.
            kwargs = loss.model_dump(mode="json")["kwargs"]
            if kwargs:
                declaration["kwargs"] = kwargs
            declarations.append(declaration)
        else:
            models = descriptor.get("resident_models")
            if descriptor.get("schema_version") != 1 or not isinstance(models, list):
                raise ValueError("Normal loss owner has an unsupported resource declaration")
            resident_models.extend(models)
            if "workspace" in descriptor:
                declarations.append({"owner": "loss", "workspace": descriptor["workspace"]})
    else:
        unknown.append("loss")
    dedicated = []
    if getattr(config, "dedicated_ema", False):
        dedicated = [item for item in resident_models if item["owner"] == "ema_reference"]
        if len(dedicated) != 1:
            raise ValueError("Dedicated EMA placement requires its declared reference model")
        resident_models = [item for item in resident_models if item["owner"] != "ema_reference"]
    return {
        "schema_version": 1,
        **({"dedicated_models": dedicated} if dedicated else {}),
        "resident_models": resident_models,
        "component_declarations": declarations,
        "unverified_stateful_owners": unknown,
    }
