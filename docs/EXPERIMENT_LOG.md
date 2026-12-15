# Experiment Log — Project 11A

## 2026-12-09 — Step 2 Initial Engine & Smoke Test
- **Run ID**: `20261209T140827Z` (`--limit 2`). `llama3.2:3b` 2/2 (7.7727 s), `qwen3:4b` 2/2 (29.7074 s).
- **Environment note**: `python` on `PATH` resolved to Python 3.8 (`TypeError: 'type' object is not subscriptable` on `dict[str, Any]`); resolved by invoking `py -3.13`.

## 2026-12-09 — Step 3 Full 20-Question Baseline Benchmark
- **Run ID**: `20261209T141519Z` (5m 2s). `llama3.2:3b` 17/20 (50.6856 s), `qwen3:4b` 20/20 under scorer v1 (246.6881 s).

## 2026-12-09 — Step 4 Scorer v2.0.0 Rescore & `qwen3:4b` `think=False`
- **Rescore (`run_20261209T141519Z_rescore_v2.json`)**: `llama3.2:3b` remained 17/20 (`format_compliant: 20/20`); `qwen3:4b` dropped from 20/20 to 18/20 (`q07`, `q14` failed strict format compliance due to LaTeX/prose).
- **`qwen3:4b` `think=False` (`20261209T142416Z`, 4m 8s)**: 0/20 (245.1089 s, 9908 eval tokens). `think=False` caused Ollama `0.40.21` to inline `</think>` reasoning into `res.text` instead of suppressing it. Deferred as non-blocking for Branch 11A.

## 2026-12-09 — Step 5 Scorer v2.1.0 & 2×2×2 Repeated-Trial Verification
- **Scorer v2.1.0**: Added `answer_correct` (`True`/`False`/`None` indeterminate for conflicting numbers) alongside `format_compliant` and `passed`.
- **Run ID**: `20261209T143234Z` (`--limit 2 --trials 2`, 8 requests, 1m 11s; reduced from 80 requests to conserve compute). `llama3.2:3b` 4/4 (12.2371 s, 8 eval tokens), `qwen3:4b` 4/4 (54.1519 s, 2142 eval tokens).

## 2026-12-09 — Hybrid Verification Extension (Step 2)
- **Implementation**: Added `src/benchmark_lab/verifier.py` (`deterministic`, `independent`, `adaptive`) with fail-closed 3-evaluator validation, isolated prompts, JSON verdict parsing, and `max_escalations` cap.
- **Verification**: `16/16` unit/regression tests passed (`0.079s`) using `_HybridFakeClient`.

## 2026-12-09 — Live Hybrid Verification Acceptance
- **Model provisioning**: Pulled `phi3:mini` (2.2 GB) and `gemma2:2b` (1.6 GB); retained `llama3.2:3b` and `qwen3:4b`.
- **Deterministic (`20261209T150420Z`, `--models llama3.2:3b --limit 1`)**: `passed=True`, `escalated=False`.
- **Independent (`20261209T150430Z`, `--models llama3.2:3b --limit 1 --evaluators qwen3:4b phi3:mini gemma2:2b`)**: `escalated=True`, `consensus=unanimous_correct`, `disagreement=False`, `ev_latency=207.1745 s`, `294` prompt / `1729` eval tokens (`qwen3:4b` 39.6846s, `phi3:mini` 86.8654s, `gemma2:2b` 80.6245s).
- **Adaptive (`20261209T151112Z`, `synthetic_indeterminate.json`)**: `escalated=False`, `answer_correct=False` (`llama3.2:3b` returned a single number, so deterministic scoring resolved without escalation).

## 2026-12-09 — Final Controlled Adaptive Escalation Acceptance
- **Run ID**: `20261209T151913Z` (controlled synthetic candidate `"10 or 20"` for `llama3.2:3b` on `q01`, `expected="408"` → deterministic `answer_correct=None` indeterminate; escalated to 3 live evaluators).
- **Results**: `escalated=True`, `consensus_status=unanimous_incorrect`, `disagreement=False`, `ev_latency=85.4887 s`, `303` prompt / `3129` eval tokens (`qwen3:4b`: `incorrect` `71.3832 s`; `phi3:mini`: `incorrect` `6.8557 s`; `gemma2:2b`: `incorrect` `7.2498 s`).
- **Scope note**: This demonstrates software functionality of the adaptive escalation pathway; evaluator reliability across broader datasets remains unverified.

## 2026-12-09 — First External Benchmark Experiment (GSM8K Held-Out 5-Question Sample)
- **Dataset**: `data/gsm8k_sample_5.json` (`gsm8k-test-5-v1`, SHA-256 `ed1a71d2360adef8653824680b5cf756e2808d0c51da966044528aa1aa235204`), from `https://huggingface.co/datasets/openai/gsm8k` (`main/test[0:5]`).
- **Run ID**: `20261209T175824Z` (4 models × 5 questions × 1 trial = 20 calls, `deterministic`, `3m 52s`):
  - `llama3.2:3b`: `1/5` (`20.00%`), `format_compliant: 1/5`, `22.3370 s` (`475` eval tokens).
  - `qwen3:4b`: `0/5` (`0.00%`), `format_compliant: 0/5`, `143.6588 s` (`6098` eval tokens).
  - `phi3:mini`: `0/5` (`0.00%`, `answer_correct: 1/5`), `format_compliant: 0/5`, `40.0354 s` (`1222` eval tokens).
  - `gemma2:2b`: `1/5` (`20.00%`), `format_compliant: 5/5`, `17.2367 s` (`30` eval tokens).
- **Retrospective manual inspection** (read-only, separate from automated `scorer.py` v2.1.0):
  - `qwen3:4b`: **5/5 (100%)** mathematically correct (`**18**`, `**3**`, `**Answer:** 70000`, `**540**`, `**Answer:** 20`), `0/5` format-compliant.
  - `llama3.2:3b`: **4/5 (80%)** mathematically correct (`gsm8k_05` wrong: `80` vs `20`), `1/5` format-compliant.
  - `phi3:mini`: **3/5 (60%)** mathematically correct (`gsm8k_03` wrong: `$5,000`; `gsm8k_05` off-topic), `0/5` format-compliant.
  - `gemma2:2b`: **1/5 (20%)** mathematically correct, `5/5` format-compliant.

## 2026-12-09 — Demonstration Experiment (`demonstration_v1.json`, `math_final_answer`)
- **Dataset**: `data/demonstration_v1.json` (`demonstration-v1`, SHA-256 `836c82f56ac7f76e55d52a8e2408d5c9ede1305ff0e5b9fdaed71c48893e0cb7`).
- **Run ID**: `20261209T182541Z` (4 models × 5 questions × 1 trial = 20 calls, `deterministic`, `temperature=0, seed=42`, `2m 12s`):
  - `qwen3:4b`: `5/5` math_correct, `2/5` format_compliant, `2/5` strict_passed, `0` indeterminate, `72.6706 s` total (`14.5341 s` mean, `14.5341 s` per math_correct), `239` prompt / `2885` eval tokens.
  - `phi3:mini`: `4/5` math_correct, `2/5` format_compliant, `1/5` strict_passed, `0` indeterminate, `18.1789 s` total (`3.6358 s` mean, `4.5447 s` per math_correct), `251` prompt / `151` eval tokens.
  - `llama3.2:3b`: `1/5` math_correct, `3/5` format_compliant, `0/5` strict_passed, `0` indeterminate, `15.5773 s` total (`3.1155 s` mean, `15.5773 s` per math_correct), `302` prompt / `55` eval tokens.
  - `gemma2:2b`: `0/5` math_correct, `5/5` format_compliant, `0/5` strict_passed, `0` indeterminate, `16.1719 s` total (`3.2344 s` mean, `n/a` per math_correct), `235` prompt / `31` eval tokens.

## EXP-P11-COMP-PREP: 5-Model Comparative Benchmark Preparation & Gemma 4 Smoke Test
- **Date**: 2026-12-10
- **Preliminary Gemma 4 Observations (Preserved)**: `gemma4:e4b-it-qat` (`ee6656371218`, `6.1 GB` download, `3.1 GB` loaded, 100% GPU, `num_ctx=4096`, `llamacpp`, `42.05–42.63 tok/s`, 3 financial runs: `12.94s`/`8.55s`/`6.26s`, `524`/`344`/`190` tokens; thinking config on latter two runs unverified).
- **Suite Built**: `src/benchmark_lab/datasets.py` -> `data/suites/suite_v1.json` (8x20 = 160 items/model). `GPQA Diamond` blocked (`HTTP 401`), `HumanEval` deferred.
- **Smoke Test**: `py -3.13 -m benchmark_lab.comparative --smoke --out results/smoke_gemma4.jsonl` completed `8` requests in `87.85s` (`$0.00`). Resume check executed `0` requests in `0.00s`.

## EXP-P11-COMP-V1: Full 5-Model Comparative Benchmark (800 Requests)
- **Date**: 2026-12-10
- **Suite**: `data/suites/suite_v1.json` (SHA-256 `3391B5B98778BFA03009CCC8A5F1B16717D69907D50845FB468430A4ABA11500`, 8x20 = 160 items/model).
- **Runtime & Spend**: `5722.71s` (`1h 35m 23s`), `$0.00`, `0` errors, `0` timeouts.
- **Results**: `phi3:mini` `96/160 (60.0%)`, `gemma2:2b` `93/160 (58.1%)`, `llama3.2:3b` `91/160 (56.9%)`, `gemma4:e4b-it-qat` `84/160 (52.5%)`, `qwen3:4b` `19/160 (11.9%)`.
- **Report**: `docs/COMPARATIVE_BENCHMARK_REPORT.md` & `results/comparative_v1_summary.json`.

## Experiment: `comparative_v1` 800-Request 5-Model Benchmark (December 10, 2026)

- **Command:** `py -3.13 -m benchmark_lab.comparative --out results/comparative_v1.jsonl`
- **Dashboard generation:** `py -3.13 -m benchmark_lab.dashboard`
- **Outcome:** `800/800` evaluations completed in `5722.71s` with `0` errors/timeouts. `phi3:mini` led accuracy (`60.0%`), `llama3.2:3b` led median latency (`2.67s`), and `gemma2:2b` led efficiency (`6.43s/correct`). `qwen3:4b` scored `11.9%` due to verbose reasoning output.
- **Limitations:** 20-item per-category sampling (`160` items/model) is not equivalent to full official benchmark suites; published reference scores are contextual only.

### Classification & Methodological Notes (`comparative_v1`)

- **Classification:** **Initial Benchmark Testing — Practice** (Scientific Research & Experimental Integrity Protocol not activated; results are not definitive model rankings).
- **GSM8K formatting/scoring anomaly & Qwen 3 thinking-mode limitations:** Recorded as key methodological findings for future harness iterations.


### Project 11A — GSM8K Scoring Closeout (`2026-12-10`)
- **Reproduction:** Scoring the saved `gemma4:e4b-it-qat` response for `gsm8k_01` in `results/comparative_v1.jsonl` against `data/suites/suite_v1.json` (`expected="48"`, `scoring_rule="numeric_final_answer"`) via `comparative.score_item` returned `{"correct": False, "format_ok": False, "reason": "scored"}`, even though the response ended with `Final Answer: 48`.
- **Root cause:** In `src/benchmark_lab/scorer.py` (`score_answer`, rule `math_final_answer`), `format_compliant` checked `_STRICT_NUMBER_RE.fullmatch(cleaned)` on the entire response rather than allowing an explicit `Final Answer: <number>` ending. Consequently, `answer_correct` was `True`, but `format_compliant` and `passed` were `False`, and `comparative.score_item` mapped `res.passed` to `correct`.
- **Fix & verification:** Updated `math_final_answer` in `src/benchmark_lab/scorer.py` so `format_compliant` accepts an explicit `Final Answer: <number>` ending (in addition to bare numbers), and added `test_gsm8k_final_answer_scoring` in `tests/test_comparative.py`. Verified `py -3.13 -m unittest discover -s tests -v` passes all **21 tests**.
- **Offline rescore of 100 saved GSM8K responses** (original benchmark files preserved):
  - `gemma2:2b`: `0/20` correct (`0/20` format_ok) → `12/20` correct (`19/20` format_ok)
  - `gemma4:e4b-it-qat`: `0/20` correct (`0/20` format_ok) → `5/20` correct (`5/20` format_ok)
  - `llama3.2:3b`: `0/20` correct (`0/20` format_ok) → `13/20` correct (`20/20` format_ok)
  - `phi3:mini`: `0/20` correct (`0/20` format_ok) → `12/20` correct (`15/20` format_ok)
  - `qwen3:4b`: `0/20` correct (`0/20` format_ok) → `3/20` correct (`3/20` format_ok)
