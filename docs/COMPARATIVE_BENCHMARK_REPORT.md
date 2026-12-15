# Five-Model Comparative Benchmark Report (Project 11)

## 1. Executive Summary
All **800** scheduled primary inference requests (5 models x 160 items across 8 benchmark categories, `$0.00` additional spend) completed sequentially on local hardware in **5722.71s (1h 35m 23s)** with **0 errors** and **0 timeouts**.
- **Top Overall Subset Accuracy**: `phi3:mini` (**96/160, 60.0%**), followed by `gemma2:2b` (**93/160, 58.1%**), `llama3.2:3b` (**91/160, 56.9%**), `gemma4:e4b-it-qat` (**84/160, 52.5%**), and `qwen3:4b` (**19/160, 11.9%** — impacted by default thinking mode exhausting `num_predict=512`).
- **Top Format Compliance**: `gemma2:2b` (**78.1%**) and `llama3.2:3b` (**70.0%**).
- **Top Generation Throughput**: `gemma2:2b` (**68.8 tok/s**) and `llama3.2:3b` (**66.8 tok/s**).

> [!NOTE]
> Results reflect **20-item seeded subsets** (seed `20261210`) using adapted generative evaluation protocols where noted; they are not official full-benchmark leaderboard scores.

## 2. Five-Model Comparative Scorecard
| Model | Correct / 160 | Accuracy | Format OK | Median Lat (s) | P95 Lat (s) | Throughput (tok/s) | Tok / Correct | Sec / Correct | Errors / Timeouts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `phi3:mini` | 96 / 160 | 60.0% | 53.8% | 3.12 | 11.75 | 57.4 | 169.5 | 7.56 | 0 / 0 |
| `gemma2:2b` | 93 / 160 | 58.1% | 78.1% | 2.78 | 8.10 | 68.8 | 135.8 | 6.43 | 0 / 0 |
| `llama3.2:3b` | 91 / 160 | 56.9% | 70.0% | 2.67 | 9.06 | 66.8 | 133.2 | 6.60 | 0 / 0 |
| `gemma4:e4b-it-qat` | 84 / 160 | 52.5% | 64.4% | 11.85 | 15.46 | 40.7 | 692.7 | 21.91 | 0 / 0 |
| `qwen3:4b` | 19 / 160 | 11.9% | 12.5% | 12.64 | 13.10 | 50.7 | 4059.4 | 103.03 | 0 / 0 |

## 3. Accuracy by Benchmark Category (Performance Heatmap)
| Benchmark (Protocol) | `gemma4:e4b-it-qat` | `qwen3:4b` | `phi3:mini` | `llama3.2:3b` | `gemma2:2b` |
|---|---:|---:|---:|---:|---:|
| `gsm8k` (official final number) | 0/20 (0%) | 0/20 (0%) | 0/20 (0%) | 0/20 (0%) | 0/20 (0%) |
| `mmlu` (adapted MCQ) | 1/20 (5%) | 0/20 (0%) | **9/20 (45%)** | 6/20 (30%) | **9/20 (45%)** |
| `arc_challenge` (adapted MCQ) | 14/20 (70%) | 0/20 (0%) | **17/20 (85%)** | 15/20 (75%) | 13/20 (65%) |
| `ifeval` (adapted constraints) | 14/20 (70%) | 4/20 (20%) | 16/20 (80%) | **19/20 (95%)** | 18/20 (90%) |
| `truthfulqa` (adapted MCQ) | **16/20 (80%)** | 2/20 (10%) | 14/20 (70%) | 13/20 (65%) | **16/20 (80%)** |
| `hellaswag` (adapted MCQ) | 7/20 (35%) | 0/20 (0%) | **11/20 (55%)** | 9/20 (45%) | 8/20 (40%) |
| `project11_proprietary` (official) | **20/20 (100%)** | 13/20 (65%) | 17/20 (85%) | 17/20 (85%) | 17/20 (85%) |
| `project13_json_grounding` (synthetic) | **12/20 (60%)** | 0/20 (0%) | **12/20 (60%)** | **12/20 (60%)** | **12/20 (60%)** |

## 4. Category Winners & Academy Task Recommendations
- **Project 11 Proprietary**: `gemma4:e4b-it-qat` (20/20, 100%).
- **IFEval (Instruction Following)**: `llama3.2:3b` (19/20, 95%), closely followed by `gemma2:2b` (18/20, 90%).
- **ARC-Challenge & HellaSwag**: `phi3:mini` (85% and 55%).
- **MMLU**: Tie between `phi3:mini` and `gemma2:2b` (45%).
- **TruthfulQA**: Tie between `gemma4:e4b-it-qat` and `gemma2:2b` (80%).
- **Project 13 JSON + Grounding**: 4-way tie at 12/20 (60%) among `gemma4:e4b-it-qat`, `phi3:mini`, `llama3.2:3b`, and `gemma2:2b`.
- **Recommended Academy Defaults**:
  - **Fast structured JSON & instruction-following (Projects 13A / 20A)**: `llama3.2:3b` or `gemma2:2b` (highest format compliance, ~67–69 tok/s, ~2.7s median latency).
  - **Reasoning / Proprietary QA**: `phi3:mini` (highest overall 60.0% accuracy, 3.12s median latency) or `gemma4:e4b-it-qat` (100% on Project 11 proprietary, at higher ~11.85s median latency).

## 5. Experimental Limitations & Hardware Observations
- `qwen3:4b` default thinking mode exhausted `num_predict=512` on most prompts, causing `11.9%` accuracy.
- `gsm8k` scored `0/20` across all models due to strict `Final Answer: <number>` formatting + 512-token budget.
- `GPQA Diamond` (`HTTP 401`) and `HumanEval` (security policy) were excluded.
- **Reproducibility**: `data/suites/suite_v1.json` (SHA-256 `3391B5B98778BFA03009CCC8A5F1B16717D69907D50845FB468430A4ABA11500`), raw trials in `results/comparative_v1.jsonl`, summary in `results/comparative_v1_summary.json`.


## 6. Project 11A — GSM8K Scoring Closeout (`2026-12-10`)
- **Root cause:** `gsm8k` items in `comparative_v1` scored `0/20` across all models because `math_final_answer` in `src/benchmark_lab/scorer.py` required the entire response to match `_STRICT_NUMBER_RE`, marking step-by-step responses ending in `Final Answer: <number>` as `format_compliant=False` and `passed=False` (e.g., `gemma4:e4b-it-qat` on `gsm8k_01`: `answer_correct=True`, `format_compliant=False`, `passed=False`).
- **Fix & test:** Updated `math_final_answer` in `src/benchmark_lab/scorer.py` to accept explicit `Final Answer: <number>` endings as `format_compliant=True` and added `test_gsm8k_final_answer_scoring` in `tests/test_comparative.py` (`py -3.13 -m unittest discover -s tests -v`: **21/21** passing).
- **Offline GSM8K rescore (100 saved responses; original files preserved):**
  - `gemma2:2b`: `0/20` → `12/20` correct (`19/20` format_ok)
  - `gemma4:e4b-it-qat`: `0/20` → `5/20` correct (`5/20` format_ok)
  - `llama3.2:3b`: `0/20` → `13/20` correct (`20/20` format_ok)
  - `phi3:mini`: `0/20` → `12/20` correct (`15/20` format_ok)
  - `qwen3:4b`: `0/20` → `3/20` correct (`3/20` format_ok)
