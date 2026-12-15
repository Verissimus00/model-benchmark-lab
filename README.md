# AI Model Benchmarking & Evaluation Lab (`model-benchmark-lab`)

A deterministic, zero-cost local benchmarking engine for evaluating and comparing open-weight LLMs (via Ollama) on accuracy, structured format compliance, latency, and throughput.

Designed to support operational model selection—balancing quality, speed, and reliability—without external API spend or cloud data exposure.

---

## Business Value & Operational Focus

Selecting local or small-footprint LLMs for production workflows requires objective, repeatable evidence rather than anecdotal testing. This lab provides:

- **Cost-Controlled Evaluation**: Runs 100% locally against `http://localhost:11434` with **$0.00** external API spend.
- **Decision-Grade Metrics**: Tracks not only accuracy, but also **format compliance**, **median/P95 latency**, **tokens/sec**, and **cost/time per correct answer** (`Tok / Correct`, `Sec / Correct`).
- **Auditability & Reproducibility**: Every run records SHA-256 fingerprints of the dataset, configuration, and client bridge alongside raw JSONL responses, summary JSON, and comparative Markdown reports.

---

## Architecture & Analytical Capabilities

- **Zero External Dependencies**: Built on Python `3.10+` (verified on Python `3.13`) using only the standard library.
- **Modular Pipeline**:
  - `src/benchmark_lab/runner.py`: Orchestrates deterministic inference (`temperature=0`, fixed seed), multi-trial runs, and artifact generation.
  - `src/benchmark_lab/scorer.py`: Supports exact/numeric matching, strict and `Final Answer:` mathematical evaluation, and adapted constraint/MCQ scoring.
  - `src/benchmark_lab/ollama_bridge.py`: Connects to `OllamaClient` (from sibling `../ollama-local-ai/ollama_client.py` or `OLLAMA_CLIENT_PATH`, with a read-only archival snapshot in `vendor/ollama_client.py`).
- **Verification Modes**: Supports `deterministic`, `independent`, and `adaptive` hybrid verification (with configurable evaluator models and escalation caps).
- **Offline Rescoring**: Preserves raw `.jsonl` trial logs so scoring logic can be refined and re-evaluated without re-running expensive inference.

---

## Verified Benchmark Results (5-Model Comparative Study)

In the [Comparative Benchmark Report](docs/COMPARATIVE_BENCHMARK_REPORT.md), **800** sequential inference requests (5 models × 160 items across 8 benchmark categories, 20-item seeded subsets) completed on local hardware with **0 errors** and **0 timeouts**:

| Model | Accuracy (160) | Format OK | Median Lat (s) | Throughput (tok/s) |
|---|---:|---:|---:|---:|
| `phi3:mini` | **60.0%** (96/160) | 53.8% | 3.12 | 57.4 |
| `gemma2:2b` | 58.1% (93/160) | **78.1%** | 2.78 | **68.8** |
| `llama3.2:3b` | 56.9% (91/160) | 70.0% | **2.67** | 66.8 |
| `gemma4:e4b-it-qat` | 52.5% (84/160) | 64.4% | 11.85 | 40.7 |
| `qwen3:4b` | 11.9% (19/160)* | 12.5% | 12.64 | 50.7 |

*\*`qwen3:4b` default thinking mode exhausted `num_predict=512` on most prompts. Following a `Final Answer:` scorer refinement, offline rescoring of saved GSM8K responses improved `llama3.2:3b` to **13/20** (`20/20` format_ok) and `gemma2:2b` / `phi3:mini` to **12/20**.*

---

## Quick Start

### Requirements
- **Python**: `3.10+` (on Windows hosts where `python` defaults to 3.8, use `py -3.13`).
- **Ollama**: Local server running on `http://localhost:11434` with target models pulled (e.g., `llama3.2:3b`, `qwen3:4b`).

### Run Unit & Regression Tests
```powershell
py -3.13 -m unittest discover -s tests -v
```

### Run Benchmarks
```powershell
$env:PYTHONPATH = "src"

# 2-question smoke test
py -3.13 -m benchmark_lab.runner --limit 2

# Repeated-trial verification (2 questions, 2 trials)
py -3.13 -m benchmark_lab.runner --limit 2 --trials 2

# Full 20-question benchmark
py -3.13 -m benchmark_lab.runner

# Hybrid adaptive verification (requires 3 distinct non-self evaluator models)
py -3.13 -m benchmark_lab.runner --verify-mode adaptive --evaluators model-a model-b model-c --max-escalations 5
```

---

## Repository Structure

- `src/benchmark_lab/`: Core benchmarking engine, scorer, and Ollama bridge.
- `tests/`: Automated unit and regression test suite.
- `data/`: Benchmark datasets (`questions_v1.json`, `demonstration_v1.json`, `gsm8k_sample_5.json`, `suites/suite_v1.json`).
- `results/`: Tracked run artifacts (`run_<UTC>_summary.json`, `run_<UTC>.jsonl`, `run_<UTC>_report.md`).
- `docs/`: [Comparative Benchmark Report](docs/COMPARATIVE_BENCHMARK_REPORT.md), [Experiment Log](docs/EXPERIMENT_LOG.md), and [Testing Notes](docs/TESTING.md).
- `vendor/`: Read-only archival snapshot of `ollama_client.py` (SHA-256 `e40fa584717b4d144d0cd25ee4b1232408afdf59ad9b788b6c2b5a30b28fad5a`).

---

## Security & Privacy Boundaries

- **100% Local Execution**: All inference runs against `localhost:11434` using public or synthetic benchmark questions.
- **No Sensitive Data**: Contains no personal data, credentials, or proprietary operational records.
- **Zero External Spend**: No paid API calls, cloud uploads, or external network dependencies during benchmarking.
