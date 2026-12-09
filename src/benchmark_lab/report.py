"""Comparative Markdown report generator for benchmark runs."""

from pathlib import Path
from typing import Any


def format_report(summary: dict[str, Any]) -> str:
    """Format a run summary dictionary into a comparative Markdown report."""
    lines = [
        f"# Benchmark Report — `{summary['run_id']}`",
        "",
        f"- **Dataset version**: `{summary['dataset_version']}` ({summary['question_count']} questions, {summary.get('trials', 1)} trial(s))",
        f"- **Dataset SHA-256**: `{summary.get('dataset_sha256', 'unknown')}`",
        f"- **Inference options**: `{summary['inference_options']}` (think=`{summary.get('think_setting', 'default')}`)",
        f"- **Verification mode**: `{summary.get('verify_mode', 'deterministic')}` (evaluators=`{summary.get('evaluators', [])}`)",
        f"- **Config fingerprint (SHA-256)**: `{summary['config_fingerprint']}`",
        f"- **Ollama client SHA-256**: `{summary.get('ollama_client_sha256', 'unknown')}`",
        "",
        "## Model Comparison",
        "",
        "| Model | Passed | Accuracy | Errors | Mean Latency (s) | Median Latency (s) | Total Latency (s) | Cold-Start Load (s) | Prompt Tokens | Eval Tokens | Digest |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for model_name, stats in summary.get("models", {}).items():
        digest = stats.get("model_digest") or f"ERROR: {stats.get('digest_error')}"
        short_digest = digest[:19] + "..." if len(digest) > 22 else digest
        cold_load = stats.get("cold_start_load_s")
        cold_str = f"{cold_load:.4f}" if cold_load is not None else "n/a"
        lines.append(
            f"| `{model_name}` | {stats['passed']}/{stats['total_executions']} | "
            f"{stats['accuracy']:.2%} | {stats['errors']} | "
            f"{stats['avg_wall_latency_s']:.4f} | {stats['median_wall_latency_s']:.4f} | "
            f"{stats['total_wall_latency_s']:.4f} | {cold_str} | "
            f"{stats['prompt_tokens_total']} | {stats['eval_tokens_total']} | `{short_digest}` |"
        )

    lines.extend(["", "## Incorrect Answers", ""])
    any_incorrect = False
    for model_name, stats in summary.get("models", {}).items():
        incorrect = stats.get("incorrect_questions", [])
        if incorrect:
            any_incorrect = True
            lines.append(f"### `{model_name}`")
            for item in incorrect:
                lines.append(
                    f"- `{item['question_id']}` (trial {item['trial']}): expected `{item['expected']}`, "
                    f"got `{item['normalized_actual']}` (raw: `{item['raw_response'][:80]}`)"
                )
    if not any_incorrect:
        lines.append("None.")

    lines.extend(
        [
            "",
            "## Cost & Measurement Notes",
            "",
            "- **API charges**: $0.00 (local Ollama execution).",
            "- **Local compute cost**: Non-zero (local GPU/CPU time, electricity, and hardware wear are not priced here; wall-clock latency, load duration, and token counts are the verified resource measurements).",
        ]
    )
    return "\n".join(lines) + "\n"


def write_report(summary: dict[str, Any], output_path: Path) -> Path:
    """Write the comparative Markdown report to disk."""
    output_path.write_text(format_report(summary), encoding="utf-8")
    return output_path
