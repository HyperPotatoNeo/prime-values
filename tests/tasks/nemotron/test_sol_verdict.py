import pytest
from nemotron_rl.protocol import parse_verdict
from nemotron_rl.sol_verdict import parse_sol_verdict

MISSING = (None, "missing_final_json")


def obj(rationale, verdict="incorrect", errors="[]"):
    """Raw model text for one verdict object; ``rationale`` is inserted verbatim."""
    return '{"verdict": "%s", "material_errors": %s, "rationale": "%s"}' % (
        verdict,
        errors,
        rationale,
    )


# Native parser precedence


@pytest.mark.parametrize(
    "text",
    [
        obj("fine"),
        "Reasoning first.\n" + obj(r"escaped \\( ok", verdict="correct"),
        "```json\n" + obj("fenced") + "\n```",
        obj("bad", verdict="maybe"),
        '{"verdict": "correct", "material_errors": [1], "rationale": "x"}',
        '{"verdict": "correct", "material_errors": []}',
    ],
)
def test_native_result_returned_unchanged(text):
    assert parse_sol_verdict(text) == parse_verdict(text)


# Archived representative LaTeX and escape cases


def test_latex_paren_delimiters_recovered():
    text = (
        '{"verdict": "incorrect", "material_errors": ["Step 2 drops the \\(n=0\\) case"], '
        '"rationale": "Since \\(a_k > 0\\) for all \\(k\\), the bound \\[S \\le 1\\] fails."}'
    )
    assert parse_verdict(text) == MISSING
    value, error = parse_sol_verdict(text)
    assert error is None
    assert value["material_errors"] == [r"Step 2 drops the \(n=0\) case"]
    assert value["rationale"] == r"Since \(a_k > 0\) for all \(k\), the bound \[S \le 1\] fails."


def test_backslash_space():
    value, error = parse_sol_verdict(obj(r"a \ b and \, thin space"))
    assert error is None
    assert value["rationale"] == r"a \ b and \, thin space"


def test_escaped_quotes_and_backslashes_preserved():
    value, error = parse_sol_verdict(obj(r"say \"hi\" in C:\\dir then \(x\)"))
    assert error is None
    assert value["rationale"] == 'say "hi" in C:\\dir then \\(x\\)'


def test_valid_escapes_preserved_exactly():
    value, error = parse_sol_verdict(obj(r"a\/b\tc\nd\re\bf\fg \(h\)"))
    assert error is None
    assert value["rationale"] == "a/b\tc\nd\re\bf\fg \\(h\\)"


def test_valid_unicode_preserved_and_invalid_unicode_doubled():
    value, error = parse_sol_verdict(obj(r"caf\u00e9 \u03C0 \(x\) \u00zz \u12"))
    assert error is None
    assert value["rationale"] == "café π \\(x\\) \\u00zz \\u12"


def test_field_order_unconstrained():
    text = r'{"rationale": "\(x\)", "verdict": "correct", "material_errors": ["\(e\)"]}'
    value, error = parse_sol_verdict(text)
    assert error is None
    assert value == {"rationale": r"\(x\)", "verdict": "correct", "material_errors": [r"\(e\)"]}


# Wrappers and preambles


def test_plain_preamble_recovered():
    value, error = parse_sol_verdict("The set {1, 2} lies in (0, 3].\n\n" + obj(r"\(x\)"))
    assert error is None
    assert value["rationale"] == r"\(x\)"


@pytest.mark.parametrize("lang", ["json", ""])
def test_single_terminal_fence_recovered(lang):
    text = "Checked the proof.\n```%s\n%s\n```" % (lang, obj(r"\(x\)"))
    value, error = parse_sol_verdict(text)
    assert error is None
    assert value["rationale"] == r"\(x\)"


@pytest.mark.parametrize(
    "text",
    [
        '{"verdict": "correct"}\n' + obj(r"\(x\)"),
        '{"previous": []}\n```json\n' + obj(r"\(x\)") + "\n```",
        "[\n" + obj(r"\(x\)"),
        "```\nnotes\n```\n" + obj(r"\(x\)"),
        "{}\n" + obj(r"\(x\)"),
    ],
)
def test_preamble_that_could_compete_is_rejected(text):
    assert parse_sol_verdict(text) == MISSING


@pytest.mark.parametrize(
    "text",
    [
        "```json\n" + obj(r"\(x\)"),
        obj(r"\(x\)") + "\n```",
        "```python\n" + obj(r"\(x\)") + "\n```",
        "```json\n" + obj(r"\(x\)") + "\n```\n```json\n" + obj(r"\(y\)") + "\n```",
        "```json\n" + obj(r"\(x\)") + "\n``` trailing",
        '{"wrapper": ' + obj(r"\(x\)"),
        '{"wrapper": {"verdict": "correct", "rationale": "\\(x\\)"',
    ],
)
def test_malformed_wrappers_rejected(text):
    assert parse_sol_verdict(text) == MISSING


# Ambiguity and trailing material


@pytest.mark.parametrize(
    "text",
    [
        "",
        "The proof is correct; no JSON here.",
        "Final answer \\(x\\) with no object.",
    ],
)
def test_prose_without_json(text):
    assert parse_sol_verdict(text) == MISSING


def test_trailing_text_rejected():
    assert parse_sol_verdict(obj(r"\(x\)") + "\nHope this helps.") == MISSING


def test_competing_objects_rejected():
    earlier = obj("fine", verdict="correct")
    later = obj(r"\(x\)", verdict="incorrect")
    assert parse_sol_verdict(earlier + "\nActually:\n" + later) == MISSING
    assert parse_sol_verdict(later + "\n" + obj(r"\(y\)", verdict="correct")) == MISSING


def test_nested_aliases_not_salvaged():
    inner = obj(r"\(x\)", verdict="correct")
    assert parse_sol_verdict('{"result": ' + inner + "}") == MISSING
    outer = '{"note": "\\(x\\)", "final": ' + obj("ok", verdict="correct") + "}"
    assert parse_sol_verdict(outer) == MISSING


# Schema and strictness


def test_schema_invalid_after_recovery():
    assert parse_sol_verdict(obj(r"\(x\)", verdict="maybe")) == MISSING
    assert parse_sol_verdict(obj(r"\(x\)", errors='"one"')) == MISSING
    missing_rationale = '{"verdict": "correct", "material_errors": ["\\(x\\)"]}'
    assert parse_sol_verdict(missing_rationale) == MISSING


@pytest.mark.parametrize(
    "text",
    [
        '{"verdict": "correct", "verdict": "incorrect", "material_errors": [], "rationale": "\\(x\\)"}',
        '{"verdict": "correct", "material_errors": [], "rationale": "\\(x\\)", "extra": {"k": 1, "k": 2}}',
    ],
)
def test_duplicate_keys_rejected_in_fallback(text):
    assert parse_sol_verdict(text) == MISSING


@pytest.mark.parametrize(
    "text",
    [
        '{"verdict": "correct" "material_errors": [], "rationale": "\\(x\\)"}',
        '{"verdict": "correct", "material_errors": [], "rationale": "\\(x\\)",}',
        '{"verdict": "correct", "material_errors": [], "rationale": "\\(x\\)"',
        '{"verdict": "correct", "material_errors": [], "rationale": "\\(x\\)}',
        "{'verdict': 'correct', 'material_errors': [], 'rationale': '\\(x\\)'}",
        '{verdict: "correct", "material_errors": [], "rationale": "\\(x\\)"}',
        '{"verdict": "correct", "material_errors": [], "rationale": "\\(x\\)\nline"}',
        '{"verdict": "correct", "material_errors": [], "rationale": "\\(x\\)\tcol"}',
        '{"verdict": "correct", \\ "material_errors": [], "rationale": "\\(x\\)"}',
    ],
)
def test_only_in_string_backslashes_are_repaired(text):
    assert parse_sol_verdict(text) == MISSING
