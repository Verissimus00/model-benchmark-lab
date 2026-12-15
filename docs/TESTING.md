# Testing — Project 11A

## Automated Unit & Regression Tests
- **Automated Unit & Regression Tests**: `py -3.13 -m unittest discover -s tests -v`: **16/16 passed** in `0.085s` (zero warnings).
- Covers: all 20 answer keys (`q01`–`q20`), `scorer.py` v2.1.0 (`answer_correct`, `format_compliant`, `passed`, indeterminate `None` for conflicting numbers, negative signs, malformed responses, explanatory prose), `ollama_bridge` SHA-256, `trials=2` persistence, and simulated hybrid verification (`deterministic`, `independent`, `adaptive`, fail-closed 3-evaluator validation, disagreement, malformed/error handling, `max_escalations`).

## Live & Rescored Benchmark Results
- **Smoke Test (`20261209T140827Z`, `--limit 2`)**: `llama3.2:3b` 2/2 (7.7727 s), `qwen3:4b` 2/2 (29.7074 s).
- **Baseline (`20261209T141519Z`, `think=default`, rescored with `scorer.py` v2.0.0)**:
  - `llama3.2:3b`: 17/20 (85.00%), `format_compliant: 20/20`, 50.6856 s total, 45 eval tokens.
  - `qwen3:4b`: 18/20 (90.00%, down from 20/20 under v1), `format_compliant: 18/20` (`q07`, `q14` failed strict format due to LaTeX/prose), 246.6881 s total, 9908 eval tokens.
- **`qwen3:4b` with `think=False` (`20261209T142416Z`)**:
  - `qwen3:4b`: 0/20 (0.00%), 0 errors, 245.1089 s total, 9908 eval tokens (`</think>` inlined into `res.text`).
- **Repeated-Trial Verification (`20261209T143234Z`, `--limit 2 --trials 2`)**:
  - `llama3.2:3b`: 4/4 (100.00%), 0 errors, mean 3.0593 s, median 2.3285 s, cold-start load 3.0943 s, 156 prompt / 8 eval tokens.
  - `qwen3:4b`: 4/4 (100.00%), 0 errors, mean 13.5380 s, median 12.6364 s, cold-start load 4.3327 s, 106 prompt / 2142 eval tokens.


## Project 11A — GSM8K Scoring Closeout (`2026-12-10`)
- **Reproduced failure:** `comparative.score_item` on saved `gsm8k_01` (`gemma4:e4b-it-qat`, ending with `Final Answer: 48`) returned `correct=False, format_ok=False` because `math_final_answer` in `src/benchmark_lab/scorer.py` required `_STRICT_NUMBER_RE.fullmatch` on the full response (`answer_correct=True`, `format_compliant=False`, `passed=False`).
- **Change:** Updated `math_final_answer` in `src/benchmark_lab/scorer.py` to treat an explicit `Final Answer: <number>` ending as `format_compliant=True`, and added `test_gsm8k_final_answer_scoring` in `tests/test_comparative.py`.
- **Verified test run:** `py -3.13 -m unittest discover -s tests -v` → **21 tests passed** (`OK`).
