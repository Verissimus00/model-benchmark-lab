"""Comparative 5-model benchmark runner with checkpointing and Ollama metrics."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from benchmark_lab.scorer import score_answer

DEFAULT_MODELS = (
    "gemma4:e4b-it-qat",
    "qwen3:4b",
    "phi3:mini",
    "llama3.2:3b",
    "gemma2:2b",
)

_MCQ_RE = re.compile(r"\b([A-D1-5])\b")


def score_item(item: Dict[str, Any], raw_response: str) -> Dict[str, Any]:
    """Deterministically score a model response according to benchmark rules."""
    rule = item["scoring_rule"]
    if rule == "mcq_letter":
        expected = str(item["expected"]).strip().upper()
        cleaned = raw_response.strip().upper()
        if cleaned == expected:
            return {"correct": True, "format_ok": True, "reason": "exact_letter"}
        match = _MCQ_RE.search(cleaned)
        if match and match.group(1) == expected:
            return {"correct": True, "format_ok": False, "reason": "extracted_letter"}
        return {"correct": False, "format_ok": bool(match), "reason": "mismatch"}

    if rule == "ifeval_adapted":
        # Adapted deterministic checker for common IFEval constraints.
        inst_list = item.get("instruction_id_list", [])
        kwargs_list = item.get("kwargs", [])
        passed = 0
        for inst, kw in zip(inst_list, kwargs_list):
            if inst == "punctuation:no_comma":
                if "," not in raw_response:
                    passed += 1
            elif inst == "detectable_format:json_format":
                try:
                    json.loads(raw_response.strip().strip("`").removeprefix("json").strip())
                    passed += 1
                except Exception:
                    pass
            elif inst == "length_constraints:number_words":
                wc = len(raw_response.split())
                relation = kw.get("relation", "at least")
                num = int(kw.get("num_words", 0))
                if (relation == "at least" and wc >= num) or (relation == "less than" and wc < num):
                    passed += 1
            else:
                # Unimplemented IFEval constraint: count as non-empty compliance only if non-empty
                if raw_response.strip():
                    passed += 1
        total = max(1, len(inst_list))
        return {"correct": passed == total, "format_ok": passed == total, "reason": f"{passed}/{total}_constraints"}

    if rule == "json_and_grounding":
        text = raw_response.strip()
        if "{" in text and "}" in text:
            text = text[text.index("{") : text.rindex("}") + 1]
        try:
            data = json.loads(text)
            json_ok = all(k in data for k in ("method", "summary", "evidence_quote"))
        except Exception:
            return {"correct": False, "format_ok": False, "reason": "invalid_json"}
        grounded = item["expected_evidence"].lower() in json.dumps(data).lower()
        return {"correct": json_ok and grounded, "format_ok": json_ok, "reason": f"json={json_ok},grounded={grounded}"}

    # Delegate to existing Project 11 scorer
    mapped_rule = "math_final_answer" if rule == "numeric_final_answer" else rule
    res = score_answer(raw_response, str(item["expected"]), mapped_rule)
    return {"correct": bool(res.passed), "format_ok": bool(res.format_compliant), "reason": getattr(res, "reason", getattr(res, "detail", "scored"))}


def call_ollama(
    model: str,
    prompt: str,
    base_url: str = "http://localhost:11434",
    timeout_s: float = 120.0,
    num_ctx: int = 4096,
    num_predict: int = 512,
    format_json: bool = False,
) -> Dict[str, Any]:
    """Call local Ollama /api/generate and return response + timing/token metrics."""
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "seed": 20261210,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    if format_json:
        payload["format"] = "json"
    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        wall_s = time.perf_counter() - t0
        return {
            "response": body.get("response", ""),
            "wall_latency_s": round(wall_s, 4),
            "load_duration_ns": body.get("load_duration"),
            "prompt_eval_count": body.get("prompt_eval_count"),
            "prompt_eval_duration_ns": body.get("prompt_eval_duration"),
            "eval_count": body.get("eval_count"),
            "eval_duration_ns": body.get("eval_duration"),
            "error": None,
            "is_timeout": False,
        }
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        wall_s = time.perf_counter() - t0
        return {
            "response": "",
            "wall_latency_s": round(wall_s, 4),
            "error": str(exc),
            "is_timeout": isinstance(exc, TimeoutError) or "timed out" in str(exc).lower(),
        }


def load_completed_keys(jsonl_path: Path) -> Set[Tuple[str, str]]:
    """Load already-completed (model, item_id) pairs for checkpoint/resume."""
    done: Set[Tuple[str, str]] = set()
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done.add((rec["model"], rec["item_id"]))
    return done


def run_benchmark(
    suite_path: Path,
    out_jsonl: Path,
    models: Tuple[str, ...] = DEFAULT_MODELS,
    smoke: bool = False,
) -> None:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    completed = load_completed_keys(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    items: List[Dict[str, Any]] = []
    for bench_name, bench_data in suite["benchmarks"].items():
        bench_items = bench_data["items"][:1] if smoke else bench_data["items"]
        items.extend(bench_items)

    t_start = time.perf_counter()
    executed = 0
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for model in models:
            for item in items:
                key = (model, item["id"])
                if key in completed:
                    continue
                res = call_ollama(
                    model=model,
                    prompt=item["prompt"],
                    format_json=(item["scoring_rule"] == "json_and_grounding"),
                )
                scored = (
                    score_item(item, res["response"])
                    if res["error"] is None
                    else {"correct": False, "format_ok": False, "reason": "inference_error"}
                )
                record = {
                    "model": model,
                    "benchmark": item["benchmark"],
                    "item_id": item["id"],
                    "protocol": item["protocol"],
                    **res,
                    "score": scored,
                }
                fh.write(json.dumps(record) + "\n")
                fh.flush()
                executed += 1
    elapsed = time.perf_counter() - t_start
    print(f"Executed {executed} requests in {elapsed:.2f}s -> {out_jsonl}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 11 Comparative Benchmark Runner")
    parser.add_argument("--suite", type=Path, default=Path("data/suites/suite_v1.json"))
    parser.add_argument("--out", type=Path, default=Path("results/comparative_v1.jsonl"))
    parser.add_argument("--smoke", action="store_true", help="Run 1 item per benchmark on gemma4:e4b-it-qat")
    args = parser.parse_args()
    models = ("gemma4:e4b-it-qat",) if args.smoke else DEFAULT_MODELS
    run_benchmark(args.suite, args.out, models=models, smoke=args.smoke)


if __name__ == "__main__":
    main()
