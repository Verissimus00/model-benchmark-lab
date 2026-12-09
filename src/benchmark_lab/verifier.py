"""Hybrid verification module: deterministic, independent (3-model), and adaptive."""

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .ollama_bridge import OllamaError
from .scorer import ScoreResult

VALID_VERIFY_MODES = ("deterministic", "independent", "adaptive")
VALID_VERDICTS = ("correct", "incorrect", "indeterminate")


@dataclass(frozen=True)
class EvaluatorResult:
    evaluator_model: str
    verdict: str
    reason: str
    raw_response: str
    parse_error: Optional[str]
    error: Optional[str]
    wall_latency_s: float
    prompt_tokens: int
    eval_tokens: int


def validate_evaluators(evaluators: tuple[str, ...], target_model: str) -> None:
    """Fail closed unless 3 distinct, non-self evaluator models are provided."""
    if len(evaluators) != 3:
        raise ValueError(
            f"Independent verification requires exactly 3 evaluators, got {len(evaluators)}."
        )
    if len(set(evaluators)) != 3:
        raise ValueError("Independent verification requires 3 distinct evaluator models.")
    if target_model in evaluators:
        raise ValueError(
            f"Self-evaluation is prohibited: target model '{target_model}' cannot be an evaluator."
        )


def parse_evaluator_response(text: str) -> tuple[str, str, Optional[str]]:
    """Parse structured JSON verdict from an evaluator response."""
    if not isinstance(text, str) or not text.strip():
        return "indeterminate", "", "empty_response"
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return "indeterminate", "", f"invalid_json: {exc.msg}"
    if not isinstance(payload, dict):
        return "indeterminate", "", "non_object_json"
    verdict = payload.get("verdict")
    reason = payload.get("reason")
    if verdict not in VALID_VERDICTS:
        return "indeterminate", "", f"invalid_verdict: {verdict!r}"
    if not isinstance(reason, str) or not reason.strip():
        return "indeterminate", "", "missing_reason"
    return verdict, reason.strip(), None


def _build_evaluator_prompt(question_prompt: str, expected: str, actual: str) -> str:
    return (
        "You are an independent evaluator. Assess whether the candidate answer matches "
        "the expected answer for the given question.\n"
        f"Question: {question_prompt}\n"
        f"Expected answer: {expected}\n"
        f"Candidate answer: {actual}\n"
        'Reply with ONLY a JSON object: {"verdict": "correct"|"incorrect"|"indeterminate", "reason": "<short reason>"}.'
    )


def run_independent_verification(
    *,
    question_prompt: str,
    expected: str,
    actual: str,
    target_model: str,
    evaluators: tuple[str, ...],
    client_factory: Callable[[str, float], Any],
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Run 3 isolated evaluators sequentially and aggregate without treating majority as proof."""
    validate_evaluators(evaluators, target_model)
    prompt = _build_evaluator_prompt(question_prompt, expected, actual)
    results: list[dict[str, Any]] = []
    total_latency = 0.0
    total_prompt_tokens = 0
    total_eval_tokens = 0

    for ev_model in evaluators:
        client = client_factory(ev_model, timeout)
        t0 = time.perf_counter()
        raw_text = ""
        err_str: Optional[str] = None
        p_tok = 0
        e_tok = 0
        try:
            res = client.generate(prompt, options={"temperature": 0, "seed": 42})
            raw_text = res.text
            p_tok = res.metrics.prompt_eval_count or 0
            e_tok = res.metrics.eval_count or 0
        except OllamaError as exc:
            err_str = f"{exc.code}: {exc}"
        latency = round(time.perf_counter() - t0, 4)
        total_latency += latency
        total_prompt_tokens += p_tok
        total_eval_tokens += e_tok

        if err_str is not None:
            verdict, reason, parse_err = "indeterminate", "", err_str
        else:
            verdict, reason, parse_err = parse_evaluator_response(raw_text)

        results.append(
            {
                "evaluator_model": ev_model,
                "verdict": verdict,
                "reason": reason,
                "raw_response": raw_text,
                "parse_error": parse_err,
                "error": err_str,
                "wall_latency_s": latency,
                "prompt_tokens": p_tok,
                "eval_tokens": e_tok,
            }
        )

    verdicts = [r["verdict"] for r in results]
    if all(v == "correct" for v in verdicts):
        consensus = "unanimous_correct"
    elif all(v == "incorrect" for v in verdicts):
        consensus = "unanimous_incorrect"
    elif all(v == "indeterminate" for v in verdicts):
        consensus = "indeterminate"
    else:
        consensus = "disputed"

    return {
        "evaluators": list(evaluators),
        "consensus_status": consensus,
        "disagreement": len(set(verdicts)) > 1,
        "total_wall_latency_s": round(total_latency, 4),
        "prompt_tokens_total": total_prompt_tokens,
        "eval_tokens_total": total_eval_tokens,
        "results": results,
    }


def should_escalate(
    score: ScoreResult,
    *,
    verify_mode: str,
    escalate_on_fail: bool,
    escalations_used: int,
    max_escalations: int,
) -> bool:
    """Determine whether to invoke independent 3-model verification."""
    if verify_mode == "deterministic":
        return False
    if verify_mode == "independent":
        return True
    if verify_mode == "adaptive":
        if escalations_used >= max_escalations:
            return False
        if score.answer_correct is None:
            return True
        if escalate_on_fail and not score.passed:
            return True
        return False
    raise ValueError(f"Unsupported verify_mode: {verify_mode!r}")
