# Architecture — Project 11A

## Repository Structure

- `pyproject.toml`: Python 3.10+ package metadata (stdlib only).
- `.gitignore`: Excludes Python caches and generated `results/*.json`, `*.jsonl`, `*.md` artifacts.
- `data/questions_v1.json`: Versioned (`1.0.0`) 20-question dataset (`numeric_match`, `normalized_text`).
- `src/benchmark_lab/ollama_bridge.py`: Explicit loader for `../ollama-local-ai/ollama_client.py` (`OLLAMA_CLIENT_PATH` override) + `client_source_sha256()`.
- `src/benchmark_lab/scorer.py`: Deterministic scorer (`SCORER_VERSION = "2.1.0"`) distinguishing `answer_correct` (`True`/`False`/`None` indeterminate), `format_compliant`, and `passed`.
- `src/benchmark_lab/verifier.py`: Hybrid verification (`deterministic`, `independent`, `adaptive`) with 3-distinct non-self evaluator validation, isolated prompts, structured JSON verdict parsing, disagreement/indeterminate tracking, and escalation caps.
- `src/benchmark_lab/runner.py`: Sequential model runner (`llama3.2:3b`, `qwen3:4b`), `model_digest()` check, `--limit`, `--trials`, `--think`, wall-clock latency + `GenerationMetrics`, SHA-256 fingerprints, JSONL/JSON persistence.
- `src/benchmark_lab/report.py`: Comparative Markdown report generator (accuracy, mean/median latency, cold-start load, tokens, incorrect answers, cost notes).
- `tests/test_benchmark_lab.py`: Automated unit & regression suite (10 tests).
- `results/`: Local run artifacts (gitignored).
- `docs/`: Living engineering documentation.
