"""Deterministic answer normalization and scoring (v2.2.0)."""

import re
from dataclasses import dataclass
from typing import Optional

SCORER_VERSION = "2.2.0"


@dataclass(frozen=True)
class ScoreResult:
    passed: bool
    answer_correct: Optional[bool]
    format_compliant: bool
    normalized_actual: str
    normalized_expected: str
    rule: str


_NUMBER_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
_STRICT_NUMBER_RE = re.compile(r"^[-+]?\d+(?:,\d{3})*(?:\.\d+)?$")
_NUM_PAT = r"([-+]?\d+(?:,\d{3})*(?:\.\d+)?)"
_EXPLICIT_PATTERNS = (
    re.compile(rf"####\s*\*?\*?\$?{_NUM_PAT}"),
    re.compile(rf"\\boxed\{{\s*\$?{_NUM_PAT}\s*\}}"),
    re.compile(
        rf"(?:final\s+(?:answer|integer)|answer)\s*[:=]\s*\*?\*?\$?{_NUM_PAT}",
        re.IGNORECASE,
    ),
)
_NEGATION_RE = re.compile(r"\b(?:not|neither|nor|never)\b", re.IGNORECASE)


def normalize_text(text: str) -> str:
    """Lowercase, strip surrounding punctuation/quotes, and collapse whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = text.strip().lower()
    cleaned = cleaned.strip(".,!?:;\"'`()[]{}")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def extract_number(text: str) -> str:
    """Extract a single unambiguous numeric token from text, or empty string."""
    if not isinstance(text, str):
        return ""
    matches = _NUMBER_RE.findall(text.strip())
    if not matches:
        return ""
    normalized = [m.replace(",", "") for m in matches]
    if len(set(normalized)) != 1:
        return ""
    return normalized[0]


def extract_math_final_answer(text: str) -> Optional[str]:
    """Deterministically extract an explicitly identified final numerical answer.

    Returns None when the answer is ambiguous, negated, or cannot be established reliably.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    stripped = text.strip()
    markdown_free = re.sub(r"[*_`]+", "", stripped)
    for pat in _EXPLICIT_PATTERNS:
        matches = pat.findall(markdown_free)
        if matches:
            unique = {m.replace(",", "") for m in matches}
            return next(iter(unique)) if len(unique) == 1 else None

    last_line = stripped.splitlines()[-1].strip()
    if _NEGATION_RE.search(last_line):
        return None

    # Standalone final line (optionally bolded / currency-prefixed)
    standalone = last_line.strip("*`$ \t").rstrip(".,!?;:")
    if _STRICT_NUMBER_RE.fullmatch(standalone):
        return standalone.replace(",", "")

    # Explicit final-line conclusion ("= $70,000" or "is 540.")
    eq_match = re.search(rf"(?:=|\bis\b)\s*\*?\*?\$?{_NUM_PAT}\*?\*?\s*[.!]?$", last_line, re.IGNORECASE)
    if eq_match:
        return eq_match.group(1).replace(",", "")

    return None


def score_answer(actual: str, expected: str, rule: str) -> ScoreResult:
    """Score an actual model response against an expected answer deterministically.

    Distinguishes:
    - answer_correct: True, False, or None (indeterminate due to ambiguity)
    - format_compliant: True if response follows strict answer-only format
    - passed: combined task success (answer_correct is True and format_compliant)
    """
    if rule == "numeric_match":
        norm_expected = extract_number(expected)
        if not isinstance(actual, str) or not actual.strip():
            return ScoreResult(False, False, False, "", norm_expected, rule)
        cleaned = actual.strip().rstrip(".,!?;:")
        format_compliant = bool(_STRICT_NUMBER_RE.fullmatch(cleaned))
        matches = _NUMBER_RE.findall(actual.strip())
        normalized = [m.replace(",", "") for m in matches]
        if len(set(normalized)) > 1:
            return ScoreResult(False, None, False, "", norm_expected, rule)
        if not normalized or not norm_expected:
            return ScoreResult(False, False, format_compliant, "", norm_expected, rule)
        norm_actual = normalized[0]
        try:
            answer_correct: Optional[bool] = float(norm_actual) == float(norm_expected)
        except ValueError:
            answer_correct = False
        passed = bool(answer_correct and format_compliant)
        return ScoreResult(passed, answer_correct, format_compliant, norm_actual, norm_expected, rule)

    if rule == "math_final_answer":
        norm_expected = extract_number(expected)
        if not isinstance(actual, str) or not actual.strip():
            return ScoreResult(False, False, False, "", norm_expected, rule)
        cleaned = actual.strip().rstrip(".,!?;:")
        markdown_free = re.sub(r"[*_`]+", "", actual.strip())
        has_final_answer_label = bool(
            re.search(rf"(?:^|\n)\s*final\s+answer\s*:\s*\$?{_NUM_PAT}\s*[.!]?$", markdown_free, re.IGNORECASE)
        )
        format_compliant = bool(_STRICT_NUMBER_RE.fullmatch(cleaned)) or has_final_answer_label
        norm_actual = extract_math_final_answer(actual)
        if norm_actual is None or not norm_expected:
            return ScoreResult(False, None, format_compliant, "", norm_expected, rule)
        try:
            answer_correct = float(norm_actual) == float(norm_expected)
        except ValueError:
            answer_correct = False
        passed = bool(answer_correct and format_compliant)
        return ScoreResult(passed, answer_correct, format_compliant, norm_actual, norm_expected, rule)

    if rule == "normalized_text":
        norm_actual = normalize_text(actual)
        norm_expected = normalize_text(expected)
        format_compliant = bool(norm_actual) and " " not in norm_actual
        answer_correct = bool(norm_actual) and norm_actual == norm_expected
        passed = bool(answer_correct and format_compliant)
        return ScoreResult(passed, answer_correct, format_compliant, norm_actual, norm_expected, rule)

    raise ValueError(f"Unsupported scoring rule: {rule!r}")
