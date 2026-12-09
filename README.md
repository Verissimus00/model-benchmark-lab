# Project 11 — AI Model Benchmarking & Evaluation Lab (Branch 11A)

Deterministic local benchmarking engine for comparing Ollama models (`llama3.2:3b`, `qwen3:4b`) against an objectively verifiable 20-question dataset (`data/questions_v1.json`).

## Objectives & Scope (Branch 11A)

Branch 11A establishes a trustworthy, reproducible local benchmarking engine. All subsequent branches (`11B`–`11G`) are deferred.

## Requirements & Dependency Arrangement

- **Python**: `3.10+` (verified on Python `3.13`; standard library only — zero external pip packages). On Windows hosts where `python` defaults to Python 3.8, invoke `py -3.13`.
- **Sibling dependency**: Reuses `OllamaClient`, `GenerationMetrics`, `GenerationResult`, and `OllamaError` from `../ollama-local-ai/ollama_client.py` via `src/benchmark_lab/ollama_bridge.py`.
  - Override path with `OLLAMA_CLIENT_PATH` if `ollama-local-ai` is located elsewhere.
  - Verified source SHA-256: `e40fa584717b4d144d0cd25ee4b1232408afdf59ad9b788b6c2b5a30b28fad5a`.
- **Local runtime**: Ollama server (`0.40.21`) running on `http://localhost:11434` with `llama3.2:3b` and `qwen3:4b` installed.

## Usage

Run automated unit & regression tests:
```powershell
py -3.13 -m unittest discover -s tests -v
```

Run a 2-question smoke test:
```powershell
$env:PYTHONPATH = "src"
py -3.13 -m benchmark_lab.runner --limit 2
```

Run a repeated-trial verification (e.g. 2 questions, 2 trials):
```powershell
$env:PYTHONPATH = "src"
py -3.13 -m benchmark_lab.runner --limit 2 --trials 2
```

Run the full 20-question benchmark (with optional `--think default|true|false` and `--verify-mode deterministic|independent|adaptive`):
```powershell
$env:PYTHONPATH = "src"
py -3.13 -m benchmark_lab.runner
```

Run with hybrid verification (requires 3 distinct non-self evaluator models):
```powershell
$env:PYTHONPATH = "src"
py -3.13 -m benchmark_lab.runner --verify-mode adaptive --evaluators model-a model-b model-c --max-escalations 5
```

## Artifacts, Preservation & Recovery

Each run writes three files under `results/` (tracked in Git for local reproducibility):
- `run_<UTC>_summary.json`: Run metadata, SHA-256 config/dataset/client fingerprints, and per-model aggregates.
- `run_<UTC>.jsonl`: Per-question raw responses, normalized answers, correctness, wall latency, token counts, and errors.
- `run_<UTC>_report.md`: Comparative Markdown report.

**Preservation & recovery note**: `results/` artifacts and a read-only snapshot of `ollama_client.py` (`vendor/ollama_client.py`, SHA-256 `e40fa584717b4d144d0cd25ee4b1232408afdf59ad9b788b6c2b5a30b28fad5a`) are tracked in local Git. Local Git provides version-control recovery on this machine; off-machine disaster recovery requires pushing or backing up the repository externally.

## Security, Privacy & Spending Boundaries

- Executes **100% locally** against `localhost:11434` using fictional/public benchmark questions only.
- **No personal data** (and no access to Project 5 encrypted storage `M:`).
- **No paid API calls**, cloud uploads, or external network dependencies during benchmarking.
