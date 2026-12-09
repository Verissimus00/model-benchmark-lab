"""Automated unit tests and regression checks for Project 11A."""

import json
import math
import string
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmark_lab.ollama_bridge import (  # noqa: E402
    GenerationMetrics,
    GenerationResult,
    OllamaClient,
    OllamaError,
    client_source_sha256,
)
from benchmark_lab.report import format_report  # noqa: E402
from benchmark_lab.runner import DEFAULT_DATASET, load_dataset, run_benchmark  # noqa: E402
from benchmark_lab.scorer import extract_number, normalize_text, score_answer  # noqa: E402
from benchmark_lab.verifier import (  # noqa: E402
    parse_evaluator_response,
    run_independent_verification,
    should_escalate,
    validate_evaluators,
)


class _FakeClient:
    def __init__(self, model: str, timeout: float):
        self.model = model
        self.timeout = timeout

    def model_digest(self) -> str:
        return f"sha256:fake-{self.model}"

    def generate(self, prompt: str, *, options=None):
        if "17 * 24" in prompt:
            return GenerationResult(
                model=self.model,
                text="408",
                metrics=GenerationMetrics(
                    total_duration=100_000_000,
                    load_duration=25_000_000,
                    prompt_eval_count=10,
                    eval_count=2,
                    eval_duration=50_000_000,
                ),
            )
        raise OllamaError("timeout", "Simulated timeout")


class TestDatasetAndAnswerKey(unittest.TestCase):
    def test_dataset_schema_and_count(self):
        data = load_dataset(DEFAULT_DATASET)
        self.assertEqual(data["dataset_version"], "1.0.0")
        questions = data["questions"]
        self.assertEqual(len(questions), 20)
        ids = [q["id"] for q in questions]
        self.assertEqual(len(set(ids)), 20)
        for q in questions:
            self.assertIn(q["rule"], ("numeric_match", "normalized_text"))
            self.assertTrue(q["prompt"].strip())
            self.assertTrue(q["expected"].strip())

    def test_independent_deterministic_answer_key(self):
        """Independently verify all 20 expected answers in questions_v1.json."""
        data = load_dataset(DEFAULT_DATASET)
        by_id = {q["id"]: q["expected"] for q in data["questions"]}
        self.assertEqual(int(by_id["q01"]), 17 * 24)
        self.assertEqual(int(by_id["q02"]), 144 // 12)
        self.assertEqual(int(by_id["q03"]), 2 ** 10)
        self.assertEqual(int(by_id["q04"]), 97 % 7)
        self.assertEqual(int(by_id["q05"]), int(0.15 * 200))
        self.assertEqual(int(by_id["q06"]), sum(range(1, 6)))
        self.assertEqual(int(by_id["q07"]), 2 * (9 + 6))
        self.assertEqual(int(by_id["q08"]), math.isqrt(225))
        self.assertEqual(int(by_id["q09"]), len("benchmark"))
        self.assertEqual(by_id["q10"], "abcd"[::-1])
        self.assertEqual(by_id["q11"], "OpenAI".lower())
        self.assertEqual(by_id["q12"], string.ascii_lowercase[2])
        self.assertEqual(int(by_id["q13"]), 8)
        self.assertEqual(int(by_id["q14"]), int("1010", 2))
        self.assertEqual(int(by_id["q15"]), 404)
        self.assertEqual(int(by_id["q16"]), 443)
        self.assertEqual(by_id["q17"], "yes")  # syllogism: A<=B & B<=C => A<=C
        self.assertEqual(int(by_id["q18"]), len([10, 20, 30, 40]))
        self.assertEqual(int(by_id["q19"]), 16 * 2)
        is_29_prime = all(29 % d != 0 for d in range(2, math.isqrt(29) + 1))
        self.assertEqual(by_id["q20"], "yes" if is_29_prime else "no")


class TestScorer(unittest.TestCase):
    def test_numeric_match_strict_and_compliant(self):
        r1 = score_answer("408.", "408", "numeric_match")
        self.assertTrue(r1.passed and r1.format_compliant)
        r2 = score_answer("1,024", "1024", "numeric_match")
        self.assertTrue(r2.passed and r2.format_compliant)
        r3 = score_answer("-42.5", "-42.5", "numeric_match")
        self.assertTrue(r3.passed and r3.format_compliant)
        self.assertFalse(score_answer("-5", "5", "numeric_match").passed)

    def test_numeric_rejects_conflicting_and_explanatory_text(self):
        r_conflict = score_answer("It is 22, not 408", "408", "numeric_match")
        self.assertFalse(r_conflict.passed)
        self.assertIsNone(r_conflict.answer_correct)
        self.assertFalse(r_conflict.format_compliant)
        r_prose = score_answer("The answer is 408.", "408", "numeric_match")
        self.assertFalse(r_prose.passed)
        self.assertTrue(r_prose.answer_correct)
        self.assertFalse(r_prose.format_compliant)

    def test_numeric_malformed_responses(self):
        for bad in ("", "   ", "NaN", "no number", None):
            res = score_answer(bad, "408", "numeric_match")  # type: ignore[arg-type]
            self.assertFalse(res.passed)
            self.assertFalse(res.format_compliant)

    def test_normalized_text(self):
        r1 = score_answer("  DCBA! ", "dcba", "normalized_text")
        self.assertTrue(r1.passed and r1.format_compliant)
        r2 = score_answer("Yes.", "yes", "normalized_text")
        self.assertTrue(r2.passed and r2.format_compliant)
        r3 = score_answer("Yes, all A are C", "yes", "normalized_text")
        self.assertFalse(r3.passed)
        self.assertFalse(r3.format_compliant)
        self.assertFalse(score_answer("", "yes", "normalized_text").passed)

    def test_invalid_rule_raises(self):
        with self.assertRaises(ValueError):
            score_answer("x", "x", "unknown_rule")

    def test_helpers(self):
        self.assertEqual(normalize_text("  Hello,  World! "), "hello, world")
        self.assertEqual(normalize_text(None), "")  # type: ignore[arg-type]
        self.assertEqual(extract_number("Result: -42.5"), "-42.5")
        self.assertEqual(extract_number("22 or 408"), "")
        self.assertEqual(extract_number(None), "")  # type: ignore[arg-type]

    def test_math_final_answer_synthetic_cases(self):
        # Explicit markers + Markdown + currency
        r1 = score_answer("Step 1: 3*4=12.\n**18**", "18", "math_final_answer")
        self.assertTrue(r1.answer_correct)
        self.assertFalse(r1.format_compliant)
        self.assertFalse(r1.passed)

        r2 = score_answer("Total is $70,000.", "70000", "math_final_answer")
        self.assertTrue(r2.answer_correct)
        self.assertFalse(r2.format_compliant)

        r3 = score_answer("#### 18", "18", "math_final_answer")
        self.assertTrue(r3.answer_correct)

        r4 = score_answer(r"\boxed{18}", "18", "math_final_answer")
        self.assertTrue(r4.answer_correct)

        # Negation / conflicting / ambiguous -> indeterminate (None)
        r_neg = score_answer("The answer is not 18.", "18", "math_final_answer")
        self.assertIsNone(r_neg.answer_correct)
        self.assertFalse(r_neg.passed)

        r_conf = score_answer("It could be 10 or 20.", "10", "math_final_answer")
        self.assertIsNone(r_conf.answer_correct)

        r_corr = score_answer("Wait, not 10, Final Answer: 18", "18", "math_final_answer")
        self.assertTrue(r_corr.answer_correct)

        # General Markdown-wrapped labels with unseen numbers
        r_md1 = score_answer("Work...\n**Answer:** 42", "42", "math_final_answer")
        self.assertTrue(r_md1.answer_correct)
        r_md2 = score_answer("Work...\n**Final Answer:** -7.5", "-7.5", "math_final_answer")
        self.assertTrue(r_md2.answer_correct)


class TestBridgeRunnerAndReport(unittest.TestCase):
    def test_bridge_exports(self):
        self.assertTrue(callable(OllamaClient))
        self.assertTrue(issubclass(OllamaError, Exception))
        self.assertEqual(len(client_source_sha256()), 64)

    def test_runner_persists_jsonl_summary_and_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = run_benchmark(
                models=("llama3.2:3b", "qwen3:4b"),
                results_dir=Path(tmp),
                limit=2,
                trials=2,
                client_factory=_FakeClient,
            )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["question_count"], 2)
            self.assertEqual(summary["trials"], 2)
            self.assertEqual(len(summary["ollama_client_sha256"]), 64)
            stats = summary["models"]["llama3.2:3b"]
            self.assertEqual(stats["total_executions"], 4)
            self.assertEqual(stats["passed"], 2)
            self.assertEqual(stats["errors"], 2)
            self.assertEqual(stats["cold_start_load_s"], 0.025)
            self.assertEqual(len(stats["incorrect_questions"]), 2)
            report_text = Path(summary["artifacts"]["report"]).read_text(encoding="utf-8")
            self.assertIn("llama3.2:3b", report_text)
            self.assertIn("Median Latency (s)", report_text)
            self.assertIn("Cold-Start Load (s)", report_text)
            self.assertIn("Incorrect Answers", report_text)
            self.assertIn("Benchmark Report", format_report(summary))


class _HybridFakeClient:
    calls: list[str] = []

    def __init__(self, model: str, timeout: float):
        self.model = model
        self.timeout = timeout

    def model_digest(self) -> str:
        return f"sha256:fake-{self.model}"

    def generate(self, prompt: str, *, options=None):
        _HybridFakeClient.calls.append(self.model)
        if self.model == "target-model":
            if "17 * 24" in prompt:
                text = "22 or 408"  # indeterminate (conflicting numbers)
            else:
                text = "12"
            return GenerationResult(
                model=self.model,
                text=text,
                metrics=GenerationMetrics(prompt_eval_count=5, eval_count=3),
            )
        if self.model == "eval-a":
            text = '{"verdict": "correct", "reason": "Matches 408."}'
        elif self.model == "eval-b":
            text = '{"verdict": "incorrect", "reason": "Conflicting numbers."}'
        elif self.model == "eval-c":
            text = "not-valid-json"
        elif self.model == "eval-err":
            raise OllamaError("timeout", "Simulated evaluator failure")
        else:
            text = '{"verdict": "indeterminate", "reason": "Unknown."}'
        return GenerationResult(
            model=self.model,
            text=text,
            metrics=GenerationMetrics(prompt_eval_count=12, eval_count=6),
        )


class TestHybridVerification(unittest.TestCase):
    def setUp(self):
        _HybridFakeClient.calls.clear()

    def test_evaluator_validation_fail_closed(self):
        with self.assertRaises(ValueError):
            validate_evaluators(("eval-a", "eval-b"), "target-model")
        with self.assertRaises(ValueError):
            validate_evaluators(("eval-a", "eval-a", "eval-b"), "target-model")
        with self.assertRaises(ValueError):
            validate_evaluators(("eval-a", "eval-b", "target-model"), "target-model")

    def test_parse_evaluator_response_malformed(self):
        v, _, err = parse_evaluator_response("bad json")
        self.assertEqual(v, "indeterminate")
        self.assertIsNotNone(err)
        v2, r2, err2 = parse_evaluator_response('{"verdict": "correct", "reason": "ok"}')
        self.assertEqual((v2, r2, err2), ("correct", "ok", None))

    def test_deterministic_mode_zero_extra_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = run_benchmark(
                models=("target-model",),
                results_dir=Path(tmp),
                limit=2,
                client_factory=_HybridFakeClient,
                verify_mode="deterministic",
            )
            self.assertEqual(_HybridFakeClient.calls, ["target-model", "target-model"])
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["models"]["target-model"]["escalations_used"], 0)

    def test_independent_three_evaluators_and_disagreement(self):
        res = run_independent_verification(
            question_prompt="What is 17 * 24?",
            expected="408",
            actual="22 or 408",
            target_model="target-model",
            evaluators=("eval-a", "eval-b", "eval-c"),
            client_factory=_HybridFakeClient,
        )
        self.assertEqual(res["consensus_status"], "disputed")
        self.assertTrue(res["disagreement"])
        self.assertEqual([r["verdict"] for r in res["results"]], ["correct", "incorrect", "indeterminate"])

    def test_evaluator_execution_failure_maps_indeterminate(self):
        res = run_independent_verification(
            question_prompt="Q",
            expected="1",
            actual="1",
            target_model="target-model",
            evaluators=("eval-a", "eval-b", "eval-err"),
            client_factory=_HybridFakeClient,
        )
        self.assertEqual(res["results"][2]["verdict"], "indeterminate")
        self.assertIn("timeout", res["results"][2]["error"])

    def test_adaptive_escalation_and_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = run_benchmark(
                models=("target-model",),
                results_dir=Path(tmp),
                limit=2,
                client_factory=_HybridFakeClient,
                verify_mode="adaptive",
                evaluators=("eval-a", "eval-b", "eval-c"),
                max_escalations=1,
            )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            stats = summary["models"]["target-model"]
            self.assertEqual(stats["escalations_used"], 1)
            self.assertEqual(stats["verification_disagreements"], 1)
            report_text = Path(summary["artifacts"]["report"]).read_text(encoding="utf-8")
            self.assertIn("Verification mode", report_text)
            self.assertIn("adaptive", report_text)

        # Verify max_escalations=0 prevents escalation
        s_indet = score_answer("22 or 408", "408", "numeric_match")
        self.assertFalse(
            should_escalate(
                s_indet,
                verify_mode="adaptive",
                escalate_on_fail=False,
                escalations_used=1,
                max_escalations=1,
            )
        )


if __name__ == "__main__":
    unittest.main()
