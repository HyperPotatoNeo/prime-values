"""Sol verdict parsing: the frozen native parser first, then a narrow escape-only fallback.

The fallback runs only when the native parser reports ``missing_final_json``. It
accepts one unambiguous final object (bare, or in a single terminal standard fence)
and only doubles backslashes inside JSON strings that cannot start a valid JSON
escape (for example LaTeX ``\\(`` or ``\\ ``). Nothing else is repaired.
"""

import json
import re

from .protocol import parse_verdict

MISSING = "missing_final_json"

_FENCE = re.compile(r"(?:^|\n)```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```$")
# Mathematical prose can contain braces. An earlier JSON object or unfinished
# wrapper makes selecting only the final verdict ambiguous.
_OBJECT_START = re.compile(r'\{\s*"')
_EARLIER_OBJECT = re.compile(r'\{\s*(?:["}]|(?:verdict|material_errors|rationale)\s*:)')
_VALID_ESCAPE = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})')


def parse_sol_verdict(text):
    """Return ``(verdict_dict, None)`` or ``(None, error)``, like ``parse_verdict``."""
    value, error = parse_verdict(text)
    if error != MISSING:
        return value, error
    candidate = _final_candidate(text)
    if candidate is None:
        return None, MISSING
    repaired = _escape_stray_backslashes(candidate)
    if repaired == candidate:
        return None, MISSING
    try:
        whole = json.loads(repaired, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None, MISSING
    if not isinstance(whole, dict):
        return None, MISSING
    parsed, _ = parse_verdict(repaired)
    return (parsed, None) if parsed is not None else (None, MISSING)


def _final_candidate(text):
    """The single final object text, or None if a wrapper or preamble is ambiguous."""
    text = text.strip()
    if "```" in text:
        fence = _FENCE.search(text)
        if fence is None or text.count("```") != 2:
            return None
        preamble, body = text[: fence.start()], fence.group(1).strip()
    else:
        start = _OBJECT_START.search(text)
        if start is None:
            return None
        preamble, body = text[: start.start()], text[start.start() :]
    preamble = preamble.strip()
    if (
        _EARLIER_OBJECT.search(preamble)
        or preamble.count("{") != preamble.count("}")
        or preamble.startswith(("[", "{", '"'))
        or preamble.endswith(("[", "{", ","))
    ):
        return None
    if not body.startswith("{") or len(_OBJECT_START.findall(body)) != 1:
        return None
    return body


def _escape_stray_backslashes(candidate):
    """Double only in-string backslashes that cannot begin a valid JSON escape."""
    out, i, in_string = [], 0, False
    while i < len(candidate):
        ch = candidate[i]
        if in_string and ch == "\\":
            escape = _VALID_ESCAPE.match(candidate, i)
            if escape:
                out.append(escape.group())
                i = escape.end()
            else:
                out.append("\\\\")
                i += 1
            continue
        if ch == '"':
            in_string = not in_string
        out.append(ch)
        i += 1
    return "".join(out)


def _reject_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate object key")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"non-standard JSON constant: {name}")
