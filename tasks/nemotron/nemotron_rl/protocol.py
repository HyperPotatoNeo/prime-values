"""Extract visible proof tokens and parse strict verdicts."""

import json
import re


def visible_ids(output_ids, close_id, eos_ids):
    """First genuine thinking-close boundary; never invent a missing boundary."""
    if close_id not in output_ids:
        return [], False, len(output_ids)
    boundary = output_ids.index(close_id)
    final = list(output_ids[boundary + 1 :])
    while final and final[-1] in eos_ids:
        final.pop()
    return final, True, boundary


def parse_verdict(text):
    """Read the final JSON object; no text rewriting or constrained decoding."""
    text = text.strip()
    fences = list(re.finditer(r"(?:^|\n)```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```", text))
    if fences and not text[fences[-1].end() :].strip():
        text = fences[-1].group(1).strip()
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, end = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if text[end:].strip() or not isinstance(value, dict):
            continue
        if value.get("verdict") not in ("correct", "incorrect", "uncertain"):
            return None, "invalid_verdict"
        if not isinstance(value.get("material_errors"), list) or not all(
            isinstance(x, str) for x in value["material_errors"]
        ):
            return None, "invalid_material_errors"
        if not isinstance(value.get("rationale"), str):
            return None, "invalid_rationale"
        return value, None
    return None, "missing_final_json"


def parse_tag_verdict(text):
    """Versioned Qwen-only output protocol; a single terminal tag, no fuzzy parsing."""
    matches = list(re.finditer(r"<verdict>(correct|incorrect|uncertain)</verdict>", text))
    if len(matches) != 1 or text[matches[0].end() :].strip():
        return None, "missing_or_ambiguous_terminal_verdict"
    return {"verdict": matches[0].group(1)}, None
