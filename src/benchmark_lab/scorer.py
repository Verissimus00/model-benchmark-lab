"""Deterministic answer normalization and scoring (v2.1.0)."""

import re
from dataclasses import dataclass
from typing import Optional

SCORER_VERSION = "2.1.0"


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


def score_answer(actual: str, expected: str, rule: str) -> ScoreResult:
    """Score an actual model response against an expected answer deterministically.

    Distinguishes:
    - answer_correct: True, False, or None (indeterminate due to conflicting numbers)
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

    if rule == "normalized_text":
        norm_actual = normalize_text(actual)
        norm_expected = normalize_text(expected)
        format_compliant = bool(norm_actual) and " " not in norm_actual
        answer_correct = bool(norm_actual) and norm_actual == norm_expected
        passed = bool(answer_correct and format_compliant)
        return ScoreResult(passed, answer_correct, format_compliant, norm_actual, norm_expected, rule)

    raise ValueError(f"Unsupported scoring rule: {rule!r}")
