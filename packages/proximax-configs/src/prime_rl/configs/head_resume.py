"""Resolve the vocabulary-head backend against the checkpoint's saved training request."""

HEAD_BACKEND_FIELD = "lm_head_stats_backend"
# These are the owners of trainer ModelConfig in a resolved RL request.
MODEL_OWNERS = (("trainer",), ("value_function",), ("orchestrator", "value_function"))


def _model(request, owner):
    for key in (*owner, "model"):
        request = request.get(key) if isinstance(request, dict) else getattr(request, key, None)
        if request is None:
            return None
    return request


def omitted_on_resume(model):
    if model is not None and HEAD_BACKEND_FIELD not in model.model_fields_set:
        # Keep an unauthored choice distinguishable across full JSON forwarding.
        # Empty wire representation also preserves the exact old scientific fingerprint.
        model.lm_head_stats_backend = None


def use_fresh_head_defaults(request):
    for owner in MODEL_OWNERS:
        model = _model(request, owner)
        if model is not None and model.lm_head_stats_backend is None:
            model.lm_head_stats_backend = "auto"


def saved_head_backends(request):
    saved = {}
    for owner in MODEL_OWNERS:
        model = _model(request, owner)
        if model is not None and HEAD_BACKEND_FIELD in model:
            if model[HEAD_BACKEND_FIELD] not in ("auto", "torch"):
                raise ValueError(f"Invalid saved {'.'.join(owner)}.model.{HEAD_BACKEND_FIELD}")
            saved[".".join(owner)] = model[HEAD_BACKEND_FIELD]
    return saved


def bind_checkpoint_heads(candidate, backends):
    """An absent historical backend meant torch; keep absence in its protected request."""
    for owner in MODEL_OWNERS:
        model = _model(candidate, owner)
        if model is None:
            continue
        saved = backends.get(".".join(owner))
        if isinstance(model, dict):
            requested = model.get(HEAD_BACKEND_FIELD)
        else:
            authored = HEAD_BACKEND_FIELD in getattr(model, "model_fields_set", ())
            requested = model.lm_head_stats_backend if authored else None
        if requested is not None and requested != (saved or "torch"):
            raise ValueError(
                f"Checkpoint {'.'.join(owner)}.model.{HEAD_BACKEND_FIELD} was {saved or 'torch'}, requested {requested}"
            )
        if not isinstance(model, dict):
            model.lm_head_stats_backend = saved
        elif saved is None:
            model.pop(HEAD_BACKEND_FIELD, None)
        else:
            model[HEAD_BACKEND_FIELD] = saved
