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
- **Verification**: `16/16` unit/regression tests passed (`0.079s`) using `_HybridFakeClient`. Live 3-model verification deferred/blocked because only 2 local models (`llama3.2:3b`, `qwen3:4b`) are installed.
