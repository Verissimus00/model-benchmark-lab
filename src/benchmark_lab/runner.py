"""Sequential local model benchmark runner with JSONL/JSON persistence."""

import argparse
import hashlib
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .ollama_bridge import OllamaClient, OllamaError, client_source_sha256
from .report import write_report
from .scorer import SCORER_VERSION, ScoreResult, score_answer
from .verifier import (
    VALID_VERIFY_MODES,
    run_independent_verification,
    should_escalate,
    validate_evaluators,
)

DEFAULT_MODELS = ("llama3.2:3b", "qwen3:4b")
DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "data" / "questions_v1.json"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
DEFAULT_OPTIONS = {"temperature": 0, "seed": 42}


def compute_fingerprint(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest of a JSON-serializable object."""
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_dataset(path: Path) -> dict:
    """Load and validate the benchmark question dataset."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "questions" not in data:
        raise ValueError(f"Invalid dataset format in {path}")
    return data


def run_benchmark(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    models: tuple[str, ...] = DEFAULT_MODELS,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    limit: Optional[int] = None,
    trials: int = 1,
    think: Optional[bool] = None,
    options: Optional[dict[str, Any]] = None,
    timeout: float = 120.0,
    client_factory: Optional[Callable[[str, float], Any]] = None,
    verify_mode: str = "deterministic",
    evaluators: tuple[str, ...] = (),
    escalate_on_fail: bool = False,
    max_escalations: int = 5,
) -> Path:
    """Run sequential benchmark across models and persist JSONL + summary JSON."""
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if verify_mode not in VALID_VERIFY_MODES:
        raise ValueError(f"Unsupported verify_mode: {verify_mode!r}")
    if max_escalations < 0:
        raise ValueError("max_escalations must be >= 0")
    if verify_mode == "independent":
        for model_name in models:
            validate_evaluators(evaluators, model_name)
    dataset_bytes = dataset_path.read_bytes()
    dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
    dataset = load_dataset(dataset_path)
    questions = dataset["questions"][:limit] if limit is not None else dataset["questions"]
    dataset_version = dataset.get("dataset_version", "unknown")
    inference_options = dict(DEFAULT_OPTIONS if options is None else options)
    factory = client_factory or (lambda m, t: OllamaClient(m, timeout=t))
    ollama_sha256 = client_source_sha256()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / f"run_{run_id}.jsonl"
    summary_path = results_dir / f"run_{run_id}_summary.json"
    report_path = results_dir / f"run_{run_id}_report.md"

    records: list[dict[str, Any]] = []
    model_summaries: dict[str, dict[str, Any]] = {}

    for model_name in models:
        client = factory(model_name, timeout)
        digest: Optional[str] = None
        digest_error: Optional[str] = None
        try:
            digest = client.model_digest()
        except OllamaError as exc:
            digest_error = f"{exc.code}: {exc}"

        passed_count = 0
        error_count = 0
        latencies: list[float] = []
        eval_tokens_total = 0
        prompt_tokens_total = 0
        cold_start_load_s: Optional[float] = None
        incorrect_questions: list[dict[str, Any]] = []
        escalations_used = 0
        verification_disagreements = 0

        for trial_idx in range(1, trials + 1):
            for q_idx, q in enumerate(questions):
                t0 = time.perf_counter()
                raw_text = ""
                err_str: Optional[str] = None
                metrics_dict: dict[str, Any] = {}
                try:
                    gen_kwargs: dict[str, Any] = {"options": inference_options}
                    if think is not None:
                        gen_kwargs["think"] = think
                    res = client.generate(q["prompt"], **gen_kwargs)
                    raw_text = res.text
                    m = res.metrics
                    metrics_dict = {
                        "total_duration_ns": m.total_duration,
                        "load_duration_ns": m.load_duration,
                        "prompt_eval_count": m.prompt_eval_count,
                        "eval_count": m.eval_count,
                        "eval_duration_ns": m.eval_duration,
                        "tokens_per_second": m.tokens_per_second,
                    }
                    if trial_idx == 1 and q_idx == 0 and m.load_duration is not None:
                        cold_start_load_s = round(m.load_duration / 1_000_000_000, 4)
                    if m.eval_count is not None:
                        eval_tokens_total += m.eval_count
                    if m.prompt_eval_count is not None:
                        prompt_tokens_total += m.prompt_eval_count
                except OllamaError as exc:
                    err_str = f"{exc.code}: {exc}"
                    error_count += 1

                wall_latency_s = round(time.perf_counter() - t0, 4)
                latencies.append(wall_latency_s)

                if err_str is None:
                    score = score_answer(raw_text, q["expected"], q["rule"])
                    passed = score.passed
                    norm_actual = score.normalized_actual
                    norm_expected = score.normalized_expected
                else:
                    score = ScoreResult(False, False, False, "", q["expected"], q["rule"])
                    passed = False
                    norm_actual = ""
                    norm_expected = q["expected"]

                independent_eval: Optional[dict[str, Any]] = None
                escalated = False
                if err_str is None and should_escalate(
                    score,
                    verify_mode=verify_mode,
                    escalate_on_fail=escalate_on_fail,
                    escalations_used=escalations_used,
                    max_escalations=max_escalations,
                ):
                    escalated = True
                    escalations_used += 1
                    independent_eval = run_independent_verification(
                        question_prompt=q["prompt"],
                        expected=q["expected"],
                        actual=raw_text,
                        target_model=model_name,
                        evaluators=evaluators,
                        client_factory=factory,
                        timeout=timeout,
                    )
                    if independent_eval["disagreement"]:
                        verification_disagreements += 1

                if passed:
                    passed_count += 1
                else:
                    incorrect_questions.append(
                        {
                            "trial": trial_idx,
                            "question_id": q["id"],
                            "expected": q["expected"],
                            "normalized_actual": norm_actual,
                            "raw_response": raw_text,
                            "error": err_str,
                        }
                    )

                record = {
                    "run_id": run_id,
                    "trial": trial_idx,
                    "dataset_version": dataset_version,
                    "dataset_sha256": dataset_sha256,
                    "model": model_name,
                    "model_digest": digest,
                    "digest_error": digest_error,
                    "question_id": q["id"],
                    "category": q["category"],
                    "rule": q["rule"],
                    "expected": q["expected"],
                    "normalized_expected": norm_expected,
                    "raw_response": raw_text,
                    "normalized_actual": norm_actual,
                    "passed": passed,
                    "answer_correct": score.answer_correct,
                    "format_compliant": score.format_compliant,
                    "verification": {
                        "mode": verify_mode,
                        "escalated": escalated,
                        "independent": independent_eval,
                    },
                    "error": err_str,
                    "wall_latency_s": wall_latency_s,
                    "metrics": metrics_dict,
                    "inference_options": inference_options,
                    "think_setting": "default" if think is None else think,
                }
                records.append(record)

        total_exec = len(questions) * trials
        model_summaries[model_name] = {
            "model_digest": digest,
            "digest_error": digest_error,
            "total_executions": total_exec,
            "passed": passed_count,
            "accuracy": round(passed_count / total_exec, 4) if total_exec else 0.0,
            "errors": error_count,
            "avg_wall_latency_s": round(sum(latencies) / total_exec, 4) if total_exec else 0.0,
            "median_wall_latency_s": round(statistics.median(latencies), 4) if latencies else 0.0,
            "total_wall_latency_s": round(sum(latencies), 4),
            "cold_start_load_s": cold_start_load_s,
            "prompt_tokens_total": prompt_tokens_total,
            "eval_tokens_total": eval_tokens_total,
            "escalations_used": escalations_used,
            "verification_disagreements": verification_disagreements,
            "incorrect_questions": incorrect_questions,
        }

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "run_id": run_id,
        "dataset_version": dataset_version,
        "dataset_sha256": dataset_sha256,
        "question_count": len(questions),
        "trials": trials,
        "scorer_version": SCORER_VERSION,
        "verify_mode": verify_mode,
        "evaluators": list(evaluators),
        "inference_options": inference_options,
        "think_setting": "default" if think is None else think,
        "ollama_client_sha256": ollama_sha256,
        "config_fingerprint": compute_fingerprint(
            {
                "dataset_version": dataset_version,
                "dataset_sha256": dataset_sha256,
                "question_ids": [q["id"] for q in questions],
                "trials": trials,
                "models": list(models),
                "inference_options": inference_options,
                "think_setting": "default" if think is None else think,
                "ollama_client_sha256": ollama_sha256,
            }
        ),
        "models": model_summaries,
        "artifacts": {
            "jsonl": str(jsonl_path),
            "summary": str(summary_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary, report_path)
    return summary_path


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run local Ollama model benchmark.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions.")
    parser.add_argument("--trials", type=int, default=1, help="Number of repeated trials.")
    parser.add_argument(
        "--think",
        choices=("default", "true", "false"),
        default="default",
        help="Explicitly set Ollama think parameter.",
    )
    parser.add_argument(
        "--verify-mode",
        choices=VALID_VERIFY_MODES,
        default="deterministic",
        help="Verification mode (default: deterministic).",
    )
    parser.add_argument(
        "--evaluators",
        nargs="+",
        default=[],
        help="Three distinct evaluator models for independent/adaptive verification.",
    )
    parser.add_argument(
        "--escalate-on-fail",
        action="store_true",
        help="In adaptive mode, also escalate when deterministic scoring fails.",
    )
    parser.add_argument(
        "--max-escalations",
        type=int,
        default=5,
        help="Maximum adaptive escalations per model.",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    think_val = None if args.think == "default" else (args.think == "true")
    summary_path = run_benchmark(
        dataset_path=args.dataset,
        models=tuple(args.models),
        results_dir=args.results_dir,
        limit=args.limit,
        trials=args.trials,
        think=think_val,
        timeout=args.timeout,
        verify_mode=args.verify_mode,
        evaluators=tuple(args.evaluators),
        escalate_on_fail=args.escalate_on_fail,
        max_escalations=args.max_escalations,
    )
    print(f"Benchmark complete. Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
