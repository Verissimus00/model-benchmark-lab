# Project 11 — Comparative Benchmark Report (`comparative_v1`)

- **Total evaluations**: 800 (160 items × 5 models)
- **Total measured model wall-clock time**: 5722.57s (~1.59h)
- **Additional expenditure**: $0.00 (100% local Ollama execution)

## Executive Scorecard

- **Highest measured accuracy**: `phi3:mini` (96/160, 60.0%)
- **Fastest median latency**: `llama3.2:3b` (2.67s median, 66.8 tok/s)
- **Best computational efficiency (seconds/correct)**: `gemma2:2b` (6.43s/correct)

## Model-to-Model Summary

| Model | Correct | Accuracy (95% Wilson CI) | Median (s) | P95 (s) | Tok/s | Toks/Correct | Sec/Correct | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phi3:mini` | 96/160 | 60.0% (52.3%–67.3%) | 3.12 | 11.75 | 57.4 | 169.5 | 7.56 | 0 |
| `gemma2:2b` | 93/160 | 58.1% (50.4%–65.5%) | 2.78 | 8.10 | 68.8 | 135.8 | 6.43 | 0 |
| `llama3.2:3b` | 91/160 | 56.9% (49.1%–64.3%) | 2.67 | 9.06 | 66.8 | 133.2 | 6.60 | 0 |
| `gemma4:e4b-it-qat` | 84/160 | 52.5% (44.8%–60.1%) | 11.85 | 15.46 | 40.7 | 692.7 | 21.91 | 0 |
| `qwen3:4b` | 19/160 | 11.9% (7.7%–17.8%) | 12.64 | 13.10 | 50.7 | 4059.4 | 103.03 | 0 |

## Category Breakdown (Accuracy %)

| Category | `phi3:mini` | `gemma2:2b` | `llama3.2:3b` | `gemma4:e4b-it-qat` | `qwen3:4b` |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K (Math) | 0% (#1) | 0% (#1) | 0% (#1) | 0% (#1) | 0% (#1) |
| MMLU (Knowledge) | 45% (#1) | 45% (#1) | 30% (#3) | 5% (#4) | 0% (#5) |
| ARC-Challenge (Science) | 85% (#1) | 65% (#4) | 75% (#2) | 70% (#3) | 0% (#5) |
| IFEval (Instruction) | 80% (#3) | 90% (#2) | 95% (#1) | 70% (#4) | 20% (#5) |
| TruthfulQA (Truthfulness) | 70% (#3) | 80% (#1) | 65% (#4) | 80% (#1) | 10% (#5) |
| HellaSwag (Commonsense) | 55% (#1) | 40% (#3) | 45% (#2) | 35% (#4) | 0% (#5) |
| Project 11 Proprietary | 85% (#2) | 85% (#2) | 85% (#2) | 100% (#1) | 65% (#5) |
| Project 13 JSON Grounding | 60% (#1) | 60% (#1) | 60% (#1) | 60% (#1) | 0% (#5) |

## Methodology & Limitations

- Each benchmark category is a 20-item sample (`160` items total per model), not a full official benchmark suite.
- `qwen3:4b` exhibited low accuracy (`11.9%`) and high token usage (`4059.4 toks/correct`) due to verbose reasoning/thinking output hitting or exceeding expected answer formatting.
- Published reference scores are contextual only (different sample sizes, prompt templates, and BF16 vs quantized local weights).
