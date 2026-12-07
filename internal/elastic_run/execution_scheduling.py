"""Verify scheduling provenance in portable checkpoint records."""

import re

SCHEMA = "execution-scheduling/1"
SETTING = "orchestrator.max_inflight_rollouts"
MAX_VALUE = 1 << 20
ORIGINS = ("SITE", "INHERITED")
_FIELDS = {"schema", "setting", "baseline", "effective", "origin", "site_value", "inherited_from"}


class SchedulingError(ValueError):
    pass


def _count(value, what):
    if type(value) is not int or not 1 <= value <= MAX_VALUE:
        raise SchedulingError(f"{what} must be an integer from 1 to {MAX_VALUE}")
    return value


def baseline(request):
    """The protected request's own cap; the override applies only to plain rollout-count batching."""
    orchestrator = request.get("orchestrator")
    if not isinstance(orchestrator, dict):
        raise SchedulingError("The protected request has no orchestrator section")
    if orchestrator.get("token_batch_size") is not None or orchestrator.get("oversampling_factor") is not None:
        raise SchedulingError(
            "An in-flight rollout override needs rollout-count batching without token_batch_size or oversampling_factor"
        )
    return _count(orchestrator.get("max_inflight_rollouts"), "The protected orchestrator.max_inflight_rollouts")


def validate(binding, *, expected_baseline=None):
    """Shape and invariants of one recorded binding; returns it unchanged."""
    if not isinstance(binding, dict) or set(binding) != _FIELDS:
        raise SchedulingError("Malformed execution scheduling binding")
    if binding["schema"] != SCHEMA or binding["setting"] != SETTING:
        raise SchedulingError("Unsupported execution scheduling binding")
    _count(binding["baseline"], "Recorded baseline")
    _count(binding["effective"], "Recorded effective cap")
    if expected_baseline is not None and binding["baseline"] != expected_baseline:
        raise SchedulingError("Recorded execution scheduling baseline differs from the protected request")
    origin, authored, parent = binding["origin"], binding["site_value"], binding["inherited_from"]
    if origin == "SITE":
        if type(authored) is not int or authored != binding["effective"] or parent is not None:
            raise SchedulingError("A site-authored binding must record its site value as the effective cap")
    elif origin == "INHERITED":
        if (
            authored is not None
            or not isinstance(parent, dict)
            or set(parent) != {"attempt_uid", "binding_sha256"}
            or not all(isinstance(parent[key], str) and parent[key] for key in parent)
            or not re.fullmatch("[0-9a-f]{64}", parent["binding_sha256"])
        ):
            raise SchedulingError("An inherited binding must name its exact source attempt record")
    else:
        raise SchedulingError("Unknown execution scheduling origin")
    return binding


def require_exportable(bundle):
    """An ordinary export carries the protected request only; refuse to drop a non-baseline cap."""
    binding = bundle.get("execution_scheduling")
    if binding is not None and binding["effective"] != binding["baseline"]:
        raise SchedulingError(
            f"This bundle was produced with max_inflight_rollouts {binding['effective']} by an execution-only "
            f"override of the protected {binding['baseline']}; ordinary export would silently drop it"
        )
