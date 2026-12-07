"""Read historical Duel RL field names at config, data and metrics boundaries."""

from collections.abc import Mapping


def canonical_duel_fields(mapping: Mapping) -> dict:
    """Rename reserved top-level fields, rejecting disagreeing aliases."""
    result = None
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        if key == "dual_rl" or key.startswith("dual_rl_"):
            canonical = "duel_rl" + key[len("dual_rl") :]
        elif key == "prime_rl_dual_rl" or key.startswith("prime_rl_dual_rl_"):
            canonical = "prime_rl_duel_rl" + key[len("prime_rl_dual_rl") :]
        else:
            continue
        if canonical in mapping and mapping[canonical] != value:
            raise ValueError(f"Conflicting Duel RL fields {key!r} and {canonical!r}")
        if result is None:
            result = dict(mapping)
        del result[key]
        result.setdefault(canonical, value)
    if result is not None:
        return result
    return mapping if isinstance(mapping, dict) else dict(mapping)
