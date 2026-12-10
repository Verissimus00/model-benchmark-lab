# Project Status — Project 11 (Branch 11A)

- **Current Checkpoint**: Project 11A — Final Functional Acceptance & Comprehensive Closeout Complete
- **Status**: All 13 prototype acceptance requirements and hybrid verification requirements (`deterministic`, `independent`, `adaptive`) verified. Ready for final engineering review.
- **Installed Ollama Models**: `llama3.2:3b`, `qwen3:4b`, `phi3:mini` (2.2 GB), `gemma2:2b` (1.6 GB).

## Verified Environment
- **Python**: `3.13` (`C:\Users\Owner\AppData\Local\Programs\Python\Python313\python.exe`; invoke via `py -3.13` because `python` on `PATH` resolves to Python 3.8).
- **Ollama**: `0.40.21` on `http://localhost:11434`, with `llama3.2:3b` and `qwen3:4b`.
- **Hardware**: AMD Ryzen 7 2700 (8 cores / 16 logical), 31.9 GB RAM, NVIDIA GeForce GTX 1660 (6144 MiB VRAM).

## Functionality-First Roadmap
- **11A**: Core benchmarking engine *(current branch — verified)*.
- **11B**: Memory retrieval and portability benchmarking *(deferred)*.
- **11C**: Advanced reasoning and behavioral evaluation *(deferred)*.
- **11D**: Semantic routing and adaptive reasoning *(deferred)*.
- **11E**: Caching and computational optimization *(deferred)*.
- **11F**: Project Strain evaluation *(deferred)*.
- **11G**: Cloud GPU evaluation *(deferred)*.

## 13 Prototype Acceptance Requirements
1. **Standardized dataset**: Verified (`data/questions_v1.json`, `1.0.0`, 20 questions).
2. **Local model integration**: Verified (`ollama_bridge.py` → `ollama_client.py`).
3. **At least two models**: Verified (`llama3.2:3b`, `qwen3:4b`).
4. **Automated execution**: Verified (`python -m benchmark_lab.runner`).
5. **Deterministic scoring**: Verified (`scorer.py` v2.1.0).
6. **Independent verification**: Verified (`test_independent_deterministic_answer_key` for `q01`–`q20`).
7. **Accuracy and latency measurement**: Verified (accuracy, mean/median/total latency, cold-start load).
8. **Cost and resource tracking**: Verified (\$0.00 API; local compute non-zero, tracked via latency and tokens).
9. **Repeated trials**: Verified (`--trials 2` live 2×2×2 run + unit test).
10. **Persistent results**: Verified (JSONL + summary JSON + SHA-256 fingerprints).
11. **Comparative reporting**: Verified (`report.py` Markdown tables).
12. **Regression protection**: Verified (10/10 automated unit & regression tests).
13. **Comprehensive documentation**: Verified (`README.md` + `docs/`).

## Resource & Time Summary
- **Live inference runs**: Smoke test (44s) + 20-question baseline (5m 2s) + `qwen3:4b` `think=False` (4m 8s) + 2×2×2 repeated-trial (1m 11s) = **11m 5s** total live inference.
- **API expenditure**: \$0.00 (0 paid API calls).
- **Unmeasured**: Local electricity cost and hardware wear (non-zero, not priced).

## GitHub Publication
- **Private Repository**: `https://github.com/Verissimus00/model-benchmark-lab`
- **Verified Commit**: `2e3ed91787812ba9c4005050e2117ff2908fe6f2` (`master` synchronized with `origin/master`).
- **Methodology**: `gh` CLI browser auth failed; direct PowerShell `git push -u origin master` via Git Credential Manager succeeded. Future backup/sync: `git push origin master`.

## Comparative 5-Model Benchmark (Phase 2 Preparation)
- **Status**: Smoke-tested and ready for full 5-model execution (awaiting approval).
- **Suite**: `data/suites/suite_v1.json` (8 benchmarks x 20 seeded items = 160 items/model, 800 total primary requests, seed `20261210`).
- **Blocked/Deferred**: `GPQA Diamond` (`HTTP 401 Unauthorized` on gated `Idavidrein/gpqa`); `HumanEval` (deferred per security policy).
- **Regression Tests**: `20/20` passed (`0.103s`).
- **Gemma 4 Smoke Test**: `8/8` requests completed in `87.85s` (`results/smoke_gemma4.jsonl`); checkpoint/resume verified (`0` requests on repeat).

## Comparative 5-Model Benchmark (Phase 3 Complete)
- **Status**: **Complete** (`800/800` requests, `0` errors, `0` timeouts, `5722.71s` / `1h 35m 23s`, `$0.00`).
- **Artifacts**: `results/comparative_v1.jsonl`, `results/comparative_v1_summary.json`, `docs/COMPARATIVE_BENCHMARK_REPORT.md`.
- **Regression Tests**: `20/20` passed.

## Comparative Benchmark `comparative_v1` & Dashboard (December 10, 2026)

- **Status:** Complete (`800/800` evaluations, `0` errors/timeouts, `5722.71s` total runtime, `$0.00` additional spend).
- **Results:**
  - `phi3:mini`: `96/160` (`60.0%`), `3.12s` median, `57.4 tok/s`, `7.56s/correct`
  - `gemma2:2b`: `93/160` (`58.1%`), `2.78s` median, `68.8 tok/s`, `6.43s/correct`
  - `llama3.2:3b`: `91/160` (`56.9%`), `2.67s` median, `66.8 tok/s`, `6.60s/correct`
  - `gemma4:e4b-it-qat`: `84/160` (`52.5%`), `11.85s` median, `40.7 tok/s`, `21.91s/correct`
  - `qwen3:4b`: `19/160` (`11.9%`), `12.64s` median, `50.7 tok/s`, `103.03s/correct`
- **Deliverables:** `results/comparative_dashboard.html`, `results/comparative_scorecard.csv`, `results/comparative_report.md`, `results/comparative_v1.jsonl`, `src/benchmark_lab/dashboard.py`.
- **Verification:** `20/20` unit tests passed (`0.148s`).

### Formal Classification: Initial Benchmark Testing — Practice

- **Classification:** **Initial Benchmark Testing — Practice** (not definitive model rankings or publication-quality research; the optional Scientific Research & Experimental Integrity Protocol was not activated).
- **Purpose:** Practical benchmarking experience, infrastructure validation, comparative model assessment, and identification of methodological weaknesses.
- **Known Methodological Limitations:**
  - **GSM8K formatting/scoring anomaly:** Strict answer-extraction/formatting rules penalize valid reasoning when final numeric formatting deviates.
  - **Qwen 3 thinking-mode limitations:** `qwen3:4b` emitted verbose `<think>` reasoning that consumed token budget and depressed strict-format accuracy (`11.9%`).
- **Preserved Artifacts:** `results/comparative_v1.jsonl`, `results/comparative_dashboard.html`, `results/comparative_scorecard.csv`, `results/comparative_report.md`, and `src/benchmark_lab/dashboard.py`.
