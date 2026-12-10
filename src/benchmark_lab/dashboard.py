"""Reusable comparative benchmark dashboard, scorecard, and report generator."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

MODEL_META: dict[str, dict[str, str]] = {
    "gemma4:e4b-it-qat": {
        "label": "Gemma 4 E4B",
        "color": "#2563eb",
        "quant": "QAT (Ollama e4b-it-qat)",
    },
    "qwen3:4b": {
        "label": "Qwen3 4B",
        "color": "#dc2626",
        "quant": "Default (Ollama qwen3:4b)",
    },
    "phi3:mini": {
        "label": "Phi-3 Mini",
        "color": "#16a34a",
        "quant": "Default (Ollama phi3:mini)",
    },
    "llama3.2:3b": {
        "label": "Llama 3.2 3B",
        "color": "#d97706",
        "quant": "Default (Ollama llama3.2:3b)",
    },
    "gemma2:2b": {
        "label": "Gemma 2 2B",
        "color": "#7c3aed",
        "quant": "Default (Ollama gemma2:2b)",
    },
}

BENCHMARK_LABELS: dict[str, str] = {
    "gsm8k": "GSM8K (Math)",
    "mmlu": "MMLU (Knowledge)",
    "arc_challenge": "ARC-Challenge (Science)",
    "ifeval": "IFEval (Instruction)",
    "truthfulqa": "TruthfulQA (Truthfulness)",
    "hellaswag": "HellaSwag (Commonsense)",
    "project11_proprietary": "Project 11 Proprietary",
    "project13_json_grounding": "Project 13 JSON Grounding",
}

# Contextual published reference scores (not directly comparable to 20-item sampled runs)
PUBLISHED_REFS: list[dict[str, str]] = [
    {
        "model": "Gemma 4 E4B",
        "benchmark": "MMLU / GSM8K",
        "score": "Contextual reference only (see Gemma 4 technical report)",
        "methodology": "Full-suite evaluation, official prompt templates, BF16/FP16",
        "url": "https://ai.google.dev/gemma",
    },
    {
        "model": "Qwen3 4B",
        "benchmark": "MMLU / GSM8K / IFEval",
        "score": "Contextual reference only (thinking-enabled vs non-thinking modes)",
        "methodology": "Full-suite evaluation, Qwen3 official harness",
        "url": "https://qwenlm.github.io/blog/qwen3/",
    },
    {
        "model": "Phi-3 Mini (3.8B)",
        "benchmark": "MMLU (~68.8%), GSM8K (~82.5%)",
        "score": "MMLU 68.8% (5-shot), GSM8K 82.5% (8-shot CoT)",
        "methodology": "Full benchmark, BF16, Microsoft Phi-3 technical report",
        "url": "https://arxiv.org/abs/2404.14219",
    },
    {
        "model": "Llama 3.2 3B",
        "benchmark": "MMLU (~63.4%), GSM8K (~77.7%), IFEval (~77.4%)",
        "score": "MMLU 63.4% (5-shot), GSM8K 77.7% (8-shot CoT), IFEval 77.4%",
        "methodology": "Full benchmark, BF16, Meta Llama 3.2 model card",
        "url": "https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct",
    },
    {
        "model": "Gemma 2 2B",
        "benchmark": "MMLU (~52.2%), GSM8K (~24.3% 5-shot / higher CoT)",
        "score": "MMLU 52.2% (5-shot), HellaSwag 73.0% (10-shot)",
        "methodology": "Full benchmark, BF16, Google Gemma 2 technical report",
        "url": "https://arxiv.org/abs/2408.00118",
    },
]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low, high) in [0, 1]."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def is_format_compliant(row: dict[str, Any]) -> bool:
    """Check whether a row passed format compliance."""
    score = row.get("score") or {}
    if "format_compliant" in score:
        return bool(score["format_compliant"])
    if "json_valid" in score:
        return bool(score["json_valid"])
    if "valid_json" in score:
        return bool(score["valid_json"])
    return not bool(row.get("error")) and not bool(row.get("is_timeout"))


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all model, category, and pairwise metrics from JSONL rows."""
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_model_bench: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_item_model: dict[tuple[str, str], bool] = {}

    benchmarks_seen: list[str] = []
    for r in rows:
        m = r["model"]
        b = r["benchmark"]
        by_model[m].append(r)
        by_model_bench[(m, b)].append(r)
        by_item_model[(r["item_id"], m)] = bool((r.get("score") or {}).get("correct"))
        if b not in benchmarks_seen:
            benchmarks_seen.append(b)

    models = sorted(by_model.keys())
    model_stats: dict[str, dict[str, Any]] = {}

    for m in models:
        mrows = by_model[m]
        n = len(mrows)
        correct = sum(1 for r in mrows if (r.get("score") or {}).get("correct"))
        fmt_ok = sum(1 for r in mrows if is_format_compliant(r))
        errors = sum(1 for r in mrows if r.get("error"))
        timeouts = sum(1 for r in mrows if r.get("is_timeout"))
        lats = sorted(float(r.get("wall_latency_s") or 0.0) for r in mrows)
        med_lat = statistics.median(lats) if lats else 0.0
        p95_lat = lats[int(0.95 * (n - 1))] if lats else 0.0
        tot_lat = sum(lats)
        eval_toks = sum(int(r.get("eval_count") or 0) for r in mrows)
        eval_ns = sum(int(r.get("eval_duration_ns") or 0) for r in mrows)
        tps = eval_toks / (eval_ns / 1e9) if eval_ns > 0 else 0.0
        ci_low, ci_high = wilson_ci(correct, n)

        model_stats[m] = {
            "model": m,
            "label": MODEL_META.get(m, {}).get("label", m),
            "color": MODEL_META.get(m, {}).get("color", "#475569"),
            "n": n,
            "correct": correct,
            "accuracy": correct / n if n else 0.0,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "format_ok": fmt_ok,
            "format_rate": fmt_ok / n if n else 0.0,
            "errors": errors,
            "timeouts": timeouts,
            "error_rate": (errors + timeouts) / n if n else 0.0,
            "median_latency_s": med_lat,
            "p95_latency_s": p95_lat,
            "total_latency_s": tot_lat,
            "tokens_per_s": tps,
            "eval_tokens": eval_toks,
            "tokens_per_correct": eval_toks / correct if correct else float("inf"),
            "seconds_per_correct": tot_lat / correct if correct else float("inf"),
        }

    # Category metrics & rankings
    cat_stats: dict[str, dict[str, dict[str, Any]]] = {}
    for b in benchmarks_seen:
        cat_stats[b] = {}
        scores_for_rank: list[tuple[float, str]] = []
        for m in models:
            brows = by_model_bench[(m, b)]
            bn = len(brows)
            bc = sum(1 for r in brows if (r.get("score") or {}).get("correct"))
            bacc = bc / bn if bn else 0.0
            bci_l, bci_h = wilson_ci(bc, bn)
            cat_stats[b][m] = {
                "n": bn,
                "correct": bc,
                "accuracy": bacc,
                "ci_low": bci_l,
                "ci_high": bci_h,
            }
            scores_for_rank.append((bacc, m))
        # Assign dense/standard competition ranks with ties
        scores_for_rank.sort(key=lambda x: x[0], reverse=True)
        for idx, (acc_val, m) in enumerate(scores_for_rank):
            rank = 1 + sum(1 for other_acc, _ in scores_for_rank if other_acc > acc_val)
            cat_stats[b][m]["rank"] = rank

    # Pairwise head-to-head matrix
    item_ids = sorted({r["item_id"] for r in rows})
    pairwise: dict[str, dict[str, dict[str, int]]] = {m: {} for m in models}
    for m1 in models:
        for m2 in models:
            w1 = w2 = ties = 0
            for iid in item_ids:
                c1 = by_item_model.get((iid, m1), False)
                c2 = by_item_model.get((iid, m2), False)
                if c1 and not c2:
                    w1 += 1
                elif c2 and not c1:
                    w2 += 1
                else:
                    ties += 1
            pairwise[m1][m2] = {"wins": w1, "losses": w2, "ties": ties}

    return {
        "total_rows": len(rows),
        "total_items": len(item_ids),
        "models": models,
        "benchmarks": benchmarks_seen,
        "model_stats": model_stats,
        "cat_stats": cat_stats,
        "pairwise": pairwise,
        "total_runtime_s": sum(s["total_latency_s"] for s in model_stats.values()),
    }


def write_scorecard_csv(metrics: dict[str, Any], out_path: Path) -> Path:
    """Write comparative_scorecard.csv."""
    fieldnames = [
        "model",
        "label",
        "evaluations",
        "correct",
        "accuracy_pct",
        "ci95_low_pct",
        "ci95_high_pct",
        "median_latency_s",
        "p95_latency_s",
        "total_latency_s",
        "tokens_per_s",
        "tokens_per_correct",
        "seconds_per_correct",
        "format_compliance_pct",
        "errors",
        "timeouts",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in sorted(metrics["models"], key=lambda x: metrics["model_stats"][x]["accuracy"], reverse=True):
            s = metrics["model_stats"][m]
            writer.writerow(
                {
                    "model": m,
                    "label": s["label"],
                    "evaluations": s["n"],
                    "correct": s["correct"],
                    "accuracy_pct": f"{s['accuracy'] * 100:.2f}",
                    "ci95_low_pct": f"{s['ci_low'] * 100:.2f}",
                    "ci95_high_pct": f"{s['ci_high'] * 100:.2f}",
                    "median_latency_s": f"{s['median_latency_s']:.3f}",
                    "p95_latency_s": f"{s['p95_latency_s']:.3f}",
                    "total_latency_s": f"{s['total_latency_s']:.2f}",
                    "tokens_per_s": f"{s['tokens_per_s']:.2f}",
                    "tokens_per_correct": f"{s['tokens_per_correct']:.1f}" if math.isfinite(s["tokens_per_correct"]) else "inf",
                    "seconds_per_correct": f"{s['seconds_per_correct']:.2f}" if math.isfinite(s["seconds_per_correct"]) else "inf",
                    "format_compliance_pct": f"{s['format_rate'] * 100:.2f}",
                    "errors": s["errors"],
                    "timeouts": s["timeouts"],
                }
            )
    return out_path


def write_comparative_report(metrics: dict[str, Any], out_path: Path) -> Path:
    """Write comparative_report.md."""
    ms = metrics["model_stats"]
    ranked = sorted(metrics["models"], key=lambda x: ms[x]["accuracy"], reverse=True)
    fastest = min(metrics["models"], key=lambda x: ms[x]["median_latency_s"])
    most_eff = min(metrics["models"], key=lambda x: ms[x]["seconds_per_correct"])

    lines = [
        "# Project 11 — Comparative Benchmark Report (`comparative_v1`)",
        "",
        f"- **Total evaluations**: {metrics['total_rows']} ({metrics['total_items']} items × {len(metrics['models'])} models)",
        f"- **Total measured model wall-clock time**: {metrics['total_runtime_s']:.2f}s (~{metrics['total_runtime_s']/3600:.2f}h)",
        "- **Additional expenditure**: $0.00 (100% local Ollama execution)",
        "",
        "## Executive Scorecard",
        "",
        f"- **Highest measured accuracy**: `{ranked[0]}` ({ms[ranked[0]]['correct']}/{ms[ranked[0]]['n']}, {ms[ranked[0]]['accuracy']:.1%})",
        f"- **Fastest median latency**: `{fastest}` ({ms[fastest]['median_latency_s']:.2f}s median, {ms[fastest]['tokens_per_s']:.1f} tok/s)",
        f"- **Best computational efficiency (seconds/correct)**: `{most_eff}` ({ms[most_eff]['seconds_per_correct']:.2f}s/correct)",
        "",
        "## Model-to-Model Summary",
        "",
        "| Model | Correct | Accuracy (95% Wilson CI) | Median (s) | P95 (s) | Tok/s | Toks/Correct | Sec/Correct | Errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in ranked:
        s = ms[m]
        lines.append(
            f"| `{m}` | {s['correct']}/{s['n']} | {s['accuracy']:.1%} ({s['ci_low']:.1%}–{s['ci_high']:.1%}) | "
            f"{s['median_latency_s']:.2f} | {s['p95_latency_s']:.2f} | {s['tokens_per_s']:.1f} | "
            f"{s['tokens_per_correct']:.1f} | {s['seconds_per_correct']:.2f} | {s['errors'] + s['timeouts']} |"
        )

    lines.extend(["", "## Category Breakdown (Accuracy %)", ""])
    header = "| Category | " + " | ".join(f"`{m}`" for m in ranked) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in ranked) + " |"
    lines.extend([header, sep])
    for b in metrics["benchmarks"]:
        row_cells = []
        for m in ranked:
            cs = metrics["cat_stats"][b][m]
            row_cells.append(f"{cs['accuracy']:.0%} (#{cs['rank']})")
        lines.append(f"| {BENCHMARK_LABELS.get(b, b)} | " + " | ".join(row_cells) + " |")

    lines.extend(
        [
            "",
            "## Methodology & Limitations",
            "",
            "- Each benchmark category is a 20-item sample (`160` items total per model), not a full official benchmark suite.",
            "- `qwen3:4b` exhibited low accuracy (`11.9%`) and high token usage (`4059.4 toks/correct`) due to verbose reasoning/thinking output hitting or exceeding expected answer formatting.",
            "- Published reference scores are contextual only (different sample sizes, prompt templates, and BF16 vs quantized local weights).",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _heatmap_color(acc: float) -> str:
    """Return subtle background color for heatmap cell."""
    if acc >= 0.75:
        return "#dcfce7"
    if acc >= 0.50:
        return "#fef9c3"
    if acc >= 0.25:
        return "#ffedd5"
    return "#fee2e2"


def write_dashboard_html(metrics: dict[str, Any], out_path: Path) -> Path:
    """Write standalone offline-capable comparative_dashboard.html."""
    ms = metrics["model_stats"]
    ranked = sorted(metrics["models"], key=lambda x: ms[x]["accuracy"], reverse=True)
    fastest = min(metrics["models"], key=lambda x: ms[x]["median_latency_s"])
    most_eff = min(metrics["models"], key=lambda x: ms[x]["seconds_per_correct"])
    ifeval_best = max(metrics["models"], key=lambda x: metrics["cat_stats"].get("ifeval", {}).get(x, {}).get("accuracy", 0.0))
    json_best = max(metrics["models"], key=lambda x: metrics["cat_stats"].get("project13_json_grounding", {}).get(x, {}).get("accuracy", 0.0))

    # Build accuracy bar chart SVG
    bar_svg_rows = []
    for i, m in enumerate(ranked):
        s = ms[m]
        y = 18 + i * 38
        w = max(4, int(s["accuracy"] * 380))
        bar_svg_rows.append(
            f'<text x="0" y="{y+16}" font-size="12" fill="#1e293b" font-family="system-ui,sans-serif">{html.escape(s["label"])}</text>'
            f'<rect x="130" y="{y}" width="{w}" height="24" rx="4" fill="{s["color"]}"/>'
            f'<text x="{138+w}" y="{y+16}" font-size="12" font-weight="600" fill="#0f172a" font-family="system-ui,sans-serif">{s["accuracy"]:.1%} ({s["correct"]}/{s["n"]})</text>'
        )
    bar_svg = f'<svg viewBox="0 0 640 220" width="100%" height="220">{"".join(bar_svg_rows)}</svg>'

    # Build Accuracy vs Median Latency Scatterplot SVG
    max_lat = max(ms[m]["median_latency_s"] for m in ranked) * 1.15 or 15.0
    scatter_pts = []
    for m in ranked:
        s = ms[m]
        cx = 60 + (s["median_latency_s"] / max_lat) * 480
        cy = 190 - (s["accuracy"] * 160)
        scatter_pts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="{s["color"]}" opacity="0.9"/>'
            f'<text x="{cx+11:.1f}" y="{cy+4:.1f}" font-size="11" fill="#0f172a" font-family="system-ui,sans-serif">{html.escape(s["label"])} ({s["median_latency_s"]:.2f}s, {s["accuracy"]:.1%})</text>'
        )
    scatter_svg = (
        '<svg viewBox="0 0 680 220" width="100%" height="220">'
        '<line x1="60" y1="190" x2="560" y2="190" stroke="#94a3b8" stroke-width="1"/>'
        '<line x1="60" y1="20" x2="60" y2="190" stroke="#94a3b8" stroke-width="1"/>'
        '<text x="300" y="212" font-size="11" fill="#475569" text-anchor="middle">Median Latency (s) →</text>'
        '<text x="18" y="105" font-size="11" fill="#475569" transform="rotate(-90 18 105)" text-anchor="middle">Accuracy →</text>'
        + "".join(scatter_pts)
        + "</svg>"
    )

    # Heatmap rows
    heatmap_rows = []
    for b in metrics["benchmarks"]:
        cells = [f"<td><strong>{html.escape(BENCHMARK_LABELS.get(b, b))}</strong></td>"]
        for m in ranked:
            cs = metrics["cat_stats"][b][m]
            bg = _heatmap_color(cs["accuracy"])
            cells.append(
                f'<td style="background:{bg};text-align:center;">'
                f'<strong>{cs["accuracy"]:.0%}</strong> ({cs["correct"]}/{cs["n"]})<br>'
                f'<span style="font-size:11px;color:#475569;">#{cs["rank"]} · CI {cs["ci_low"]:.0%}–{cs["ci_high"]:.0%}</span>'
                f"</td>"
            )
        heatmap_rows.append("<tr>" + "".join(cells) + "</tr>")

    # Pairwise matrix rows
    pair_rows = []
    for m1 in ranked:
        cells = [f'<td><strong>{html.escape(ms[m1]["label"])}</strong></td>']
        for m2 in ranked:
            if m1 == m2:
                cells.append('<td style="text-align:center;color:#94a3b8;">—</td>')
            else:
                p = metrics["pairwise"][m1][m2]
                cells.append(f'<td style="text-align:center;">{p["wins"]}W / {p["losses"]}L / {p["ties"]}T</td>')
        pair_rows.append("<tr>" + "".join(cells) + "</tr>")

    # Sortable model table rows
    model_rows = []
    for m in ranked:
        s = ms[m]
        model_rows.append(
            "<tr>"
            f'<td><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:{s["color"]};margin-right:6px;"></span><strong>{html.escape(s["label"])}</strong><br><span style="font-size:11px;color:#64748b;">{html.escape(m)}</span></td>'
            f'<td>{s["correct"]}/{s["n"]}</td>'
            f'<td>{s["accuracy"]*100:.1f}%</td>'
            f'<td>{s["ci_low"]*100:.1f}%–{s["ci_high"]*100:.1f}%</td>'
            f'<td>{s["median_latency_s"]:.2f}s</td>'
            f'<td>{s["p95_latency_s"]:.2f}s</td>'
            f'<td>{s["tokens_per_s"]:.1f}</td>'
            f'<td>{s["tokens_per_correct"]:.1f}</td>'
            f'<td>{s["seconds_per_correct"]:.2f}s</td>'
            f'<td>{s["errors"]+s["timeouts"]}</td>'
            "</tr>"
        )

    pub_rows = []
    for ref in PUBLISHED_REFS:
        pub_rows.append(
            "<tr>"
            f'<td><strong>{html.escape(ref["model"])}</strong></td>'
            f'<td>{html.escape(ref["benchmark"])}</td>'
            f'<td>{html.escape(ref["score"])}</td>'
            f'<td>{html.escape(ref["methodology"])}</td>'
            f'<td><a href="{html.escape(ref["url"])}" target="_blank" rel="noopener">{html.escape(ref["url"])}</a></td>'
            "</tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Project 11 — Comparative Benchmark Dashboard</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; line-height: 1.5; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
  h1, h2, h3 {{ margin-top: 0; color: #0f172a; }}
  .subtitle {{ color: #475569; margin-bottom: 24px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .card-label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }}
  .card-val {{ font-size: 20px; font-weight: 700; margin: 6px 0 4px; }}
  .card-sub {{ font-size: 13px; color: #475569; }}
  .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px; margin-bottom: 24px; overflow-x: auto; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; margin-bottom: 24px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; cursor: pointer; user-select: none; }}
  th:hover {{ background: #e2e8f0; }}
</style>
</head>
<body>
<div class="container">
  <h1>Project 11 — Comparative Benchmark Dashboard</h1>
  <p class="subtitle">800 local Ollama evaluations (160 items × 5 models × 8 categories) · Total model runtime: {metrics["total_runtime_s"]:.1f}s (~{metrics["total_runtime_s"]/3600:.2f}h) · Additional spend: $0.00</p>

  <div class="cards">
    <div class="card"><div class="card-label">Highest Accuracy</div><div class="card-val">{html.escape(ms[ranked[0]]["label"])}</div><div class="card-sub">{ms[ranked[0]]["accuracy"]:.1%} ({ms[ranked[0]]["correct"]}/{ms[ranked[0]]["n"]})</div></div>
    <div class="card"><div class="card-label">Fastest Median Latency</div><div class="card-val">{html.escape(ms[fastest]["label"])}</div><div class="card-sub">{ms[fastest]["median_latency_s"]:.2f}s median · {ms[fastest]["tokens_per_s"]:.1f} tok/s</div></div>
    <div class="card"><div class="card-label">Best Efficiency (s/correct)</div><div class="card-val">{html.escape(ms[most_eff]["label"])}</div><div class="card-sub">{ms[most_eff]["seconds_per_correct"]:.2f}s / correct</div></div>
    <div class="card"><div class="card-label">Best Instruction (IFEval)</div><div class="card-val">{html.escape(ms[ifeval_best]["label"])}</div><div class="card-sub">{metrics["cat_stats"].get("ifeval", {}).get(ifeval_best, {}).get("accuracy", 0):.0%} on IFEval sample</div></div>
    <div class="card"><div class="card-label">Best JSON Grounding</div><div class="card-val">{html.escape(ms[json_best]["label"])}</div><div class="card-sub">{metrics["cat_stats"].get("project13_json_grounding", {}).get(json_best, {}).get("accuracy", 0):.0%} on P13 JSON sample</div></div>
  </div>

  <div class="grid-2">
    <div class="panel"><h3>Overall Accuracy</h3>{bar_svg}</div>
    <div class="panel"><h3>Accuracy vs. Median Latency</h3>{scatter_svg}</div>
  </div>

  <div class="panel">
    <h2>Model-to-Model Scorecard (Click headers to sort)</h2>
    <table id="scorecard-table">
      <thead><tr><th>Model</th><th>Correct</th><th>Accuracy %</th><th>95% Wilson CI</th><th>Median (s)</th><th>P95 (s)</th><th>Tok/s</th><th>Toks/Correct</th><th>Sec/Correct</th><th>Errors</th></tr></thead>
      <tbody>{"".join(model_rows)}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>8-Category Performance Heatmap</h2>
    <table>
      <thead><tr><th>Category</th>{"".join(f'<th style="text-align:center;">{html.escape(ms[m]["label"])}</th>' for m in ranked)}</tr></thead>
      <tbody>{"".join(heatmap_rows)}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Pairwise Head-to-Head Matrix (Row vs. Column: Wins / Losses / Ties)</h2>
    <table>
      <thead><tr><th>Model</th>{"".join(f'<th style="text-align:center;">{html.escape(ms[m]["label"])}</th>' for m in ranked)}</tr></thead>
      <tbody>{"".join(pair_rows)}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Contextual Published Reference Scores</h2>
    <p style="font-size:13px;color:#475569;">Contextual reference only: published scores use full benchmark suites, official prompt harnesses, and BF16/FP16 weights, whereas this run evaluates 20-item local samples under quantized Ollama inference.</p>
    <table>
      <thead><tr><th>Model</th><th>Benchmarks</th><th>Published Reference</th><th>Methodology</th><th>Source</th></tr></thead>
      <tbody>{"".join(pub_rows)}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Practical Academy Recommendations &amp; Limitations</h2>
    <ul>
      <li><strong>Highest overall accuracy:</strong> <code>{html.escape(ranked[0])}</code> ({ms[ranked[0]]["accuracy"]:.1%}) — best when accuracy is the primary goal.</li>
      <li><strong>Best speed &amp; computational efficiency:</strong> <code>{html.escape(fastest)}</code> ({ms[fastest]["median_latency_s"]:.2f}s median) and <code>{html.escape(most_eff)}</code> ({ms[most_eff]["seconds_per_correct"]:.2f}s/correct) — best for interactive local loops.</li>
      <li><strong>Methodology &amp; limitations:</strong> 20-item per-category sampling (160 items/model); <code>qwen3:4b</code> scored 11.9% due to verbose reasoning output; zero-cost local Ollama execution on a single workstation.</li>
    </ul>
  </div>
</div>
<script>
document.querySelectorAll('#scorecard-table th').forEach((th, idx) => {{
  th.addEventListener('click', () => {{
    const tbody = th.closest('table').querySelector('tbody');
    const rows = Array.from(tbody.querySelectorAll('tr'));
    const asc = th.dataset.asc !== 'true';
    th.dataset.asc = asc;
    rows.sort((a, b) => {{
      const va = a.children[idx].innerText.replace(/[^0-9.-]/g, '');
      const vb = b.children[idx].innerText.replace(/[^0-9.-]/g, '');
      const na = parseFloat(va), nb = parseFloat(vb);
      if (!isNaN(na) && !isNaN(nb)) return asc ? na - nb : nb - na;
      return asc ? a.children[idx].innerText.localeCompare(b.children[idx].innerText)
                 : b.children[idx].innerText.localeCompare(a.children[idx].innerText);
    }});
    rows.forEach(r => tbody.appendChild(r));
  }});
}});
</script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def generate_all(input_path: Path, out_dir: Path) -> dict[str, Path]:
    """Generate CSV scorecard, Markdown report, and HTML dashboard from JSONL."""
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = compute_metrics(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "csv": write_scorecard_csv(metrics, out_dir / "comparative_scorecard.csv"),
        "md": write_comparative_report(metrics, out_dir / "comparative_report.md"),
        "html": write_dashboard_html(metrics, out_dir / "comparative_dashboard.html"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate comparative benchmark dashboard and reports.")
    parser.add_argument("--input", type=Path, default=Path("results/comparative_v1.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    outputs = generate_all(args.input, args.out_dir)
    for k, p in outputs.items():
        print(f"{k}: {p}")


if __name__ == "__main__":
    main()
