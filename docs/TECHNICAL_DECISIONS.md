# Technical Decisions — Project 11A

1. **Reuse `ollama-local-ai/ollama_client.py` via `ollama_bridge.py`**: Avoids duplicating HTTP/metrics/error-handling code while making the sibling dependency explicit and overridable via `OLLAMA_CLIENT_PATH`.
2. **Standard library only**: Zero external pip dependencies (`lm_eval`, `promptfoo`, etc. are not installed) keeps setup deterministic and fast.
3. **Deterministic scoring (`numeric_match`, `normalized_text`)**: No LLM-as-judge; all 20 questions have objective answers.
4. **Three-way scoring (`scorer.py` v2.1.0)**: Distinguishes `answer_correct` (`True`/`False`/`None` indeterminate for conflicting numbers), `format_compliant`, and `passed` (`answer_correct is True and format_compliant`) to prevent false positives from explanatory prose or conflicting numbers.
5. **Sequential model execution**: `llama3.2:3b` and `qwen3:4b` run one after another to fit within 6 GiB GTX 1660 VRAM.
6. **Reduced repeated-trial verification (80 → 8 requests)**: Live repeated-trial verification used 2 questions × 2 models × 2 trials (8 requests, 1m 11s) rather than 20 × 2 × 2 (80 requests, ~10m) to conserve local compute while still proving `--trials` persistence and repeatability.
7. **Local compute cost accounting**: Local runs have \$0.00 API charges, but non-zero local compute cost (GPU/CPU time, electricity, hardware wear), tracked via wall-clock latency and token counts.
8. **Synchronous stdlib hybrid verification (`verifier.py`)**: Reuses Project 4's structured-verdict and disagreement concepts without importing Project 4's async/OpenRouter stack; fails closed unless 3 distinct, non-self evaluators are provided, and never treats majority/unanimous agreement as proof of correctness.
9. **Post-baseline `math_final_answer` rule (`scorer.py` v2.2.0)**: Added alongside unchanged `numeric_match` and `normalized_text` rules. Prioritizes reliable extraction of explicit final-answer markers over coverage, returning `answer_correct=None` (indeterminate) for ambiguous or negated conclusions.
