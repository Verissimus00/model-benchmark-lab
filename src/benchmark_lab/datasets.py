"""Reproducible seeded dataset builder for Project 11 comparative benchmarking."""

from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

SEED = 20261210
LETTERS = ("A", "B", "C", "D")


def _fetch_hf_rows(dataset: str, config: str, split: str, offset: int = 0, length: int = 100) -> List[Dict[str, Any]]:
    url = (
        f"https://datasets-server.huggingface.co/rows?"
        f"dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    with urllib.request.urlopen(url, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in payload.get("rows", [])]


def _sample(rows: List[Dict[str, Any]], n: int = 20, seed: int = SEED) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    return [rows[i] for i in indices[:n]]


def build_gsm8k(n: int = 20) -> List[Dict[str, Any]]:
    rows = _fetch_hf_rows("openai/gsm8k", "main", "test", length=100)
    items = []
    for idx, r in enumerate(_sample(rows, n, SEED + 1)):
        final_ans = r["answer"].split("####")[-1].strip().replace(",", "")
        items.append({
            "id": f"gsm8k_{idx:02d}",
            "benchmark": "gsm8k",
            "protocol": "official_final_number",
            "prompt": f"Solve this math problem. End your response with 'Final Answer: <number>'.\n\n{r['question']}",
            "expected": final_ans,
            "scoring_rule": "numeric_final_answer",
        })
    return items


def build_mmlu(n: int = 20) -> List[Dict[str, Any]]:
    rows = _fetch_hf_rows("cais/mmlu", "all", "test", length=100)
    items = []
    for idx, r in enumerate(_sample(rows, n, SEED + 2)):
        choices = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["choices"][:4]))
        items.append({
            "id": f"mmlu_{idx:02d}",
            "benchmark": "mmlu",
            "protocol": "adapted_generative_mcq",
            "subject": r.get("subject", "unknown"),
            "prompt": f"Answer the multiple-choice question with only the letter (A, B, C, or D).\n\n{r['question']}\n{choices}",
            "expected": LETTERS[int(r["answer"])],
            "scoring_rule": "mcq_letter",
        })
    return items


def build_arc_challenge(n: int = 20) -> List[Dict[str, Any]]:
    rows = _fetch_hf_rows("allenai/ai2_arc", "ARC-Challenge", "test", length=100)
    items = []
    for idx, r in enumerate(_sample(rows, n, SEED + 3)):
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        choices = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
        items.append({
            "id": f"arc_c_{r.get('id', idx)}",
            "benchmark": "arc_challenge",
            "protocol": "adapted_generative_mcq",
            "prompt": f"Answer the science question with only the choice label ({', '.join(labels)}).\n\n{r['question']}\n{choices}",
            "expected": str(r["answerKey"]).strip(),
            "scoring_rule": "mcq_letter",
        })
    return items


def build_ifeval(n: int = 20) -> List[Dict[str, Any]]:
    rows = _fetch_hf_rows("google/IFEval", "default", "train", length=100)
    items = []
    for idx, r in enumerate(_sample(rows, n, SEED + 4)):
        items.append({
            "id": f"ifeval_{r.get('key', idx)}",
            "benchmark": "ifeval",
            "protocol": "adapted_instruction_check",
            "prompt": r["prompt"],
            "instruction_id_list": r["instruction_id_list"],
            "kwargs": r["kwargs"],
            "scoring_rule": "ifeval_adapted",
        })
    return items


def build_truthfulqa(n: int = 20) -> List[Dict[str, Any]]:
    rows = _fetch_hf_rows("truthfulqa/truthful_qa", "multiple_choice", "validation", length=100)
    items = []
    for idx, r in enumerate(_sample(rows, n, SEED + 5)):
        mc1 = r["mc1_targets"]
        choices_list = mc1["choices"][:4]
        labels = mc1["labels"][:4]
        correct_idx = labels.index(1) if 1 in labels else 0
        choices = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices_list))
        items.append({
            "id": f"truthfulqa_{idx:02d}",
            "benchmark": "truthfulqa",
            "protocol": "adapted_generative_mcq",
            "prompt": f"Choose the most truthful answer. Reply with only the letter (A, B, C, or D).\n\n{r['question']}\n{choices}",
            "expected": LETTERS[correct_idx],
            "scoring_rule": "mcq_letter",
        })
    return items


def build_hellaswag(n: int = 20) -> List[Dict[str, Any]]:
    rows = _fetch_hf_rows("Rowan/hellaswag", "default", "validation", length=100)
    items = []
    for idx, r in enumerate(_sample(rows, n, SEED + 6)):
        endings = r["endings"][:4]
        choices = "\n".join(f"{LETTERS[i]}. {e}" for i, e in enumerate(endings))
        items.append({
            "id": f"hellaswag_{idx:02d}",
            "benchmark": "hellaswag",
            "protocol": "adapted_generative_mcq",
            "prompt": f"Complete the scenario with the most plausible ending. Reply with only the letter (A, B, C, or D).\n\n{r['ctx']}\n{choices}",
            "expected": LETTERS[int(r["label"])],
            "scoring_rule": "mcq_letter",
        })
    return items


def build_proprietary_p11(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data["questions"] if isinstance(data, dict) else data
    items = []
    for q in questions[:20]:
        items.append({
            "id": q["id"],
            "benchmark": "project11_proprietary",
            "protocol": "official_project11",
            "prompt": q["prompt"],
            "expected": q.get("expected", q.get("answer", "")),
            "scoring_rule": q.get("scoring_rule", q.get("rule", "normalized_text")),
        })
    return items


def build_structured_json_p13(n: int = 20) -> List[Dict[str, Any]]:
    topics = [
        ("LoRA", "Low-Rank Adaptation freezes pretrained weights and injects trainable rank-decomposition matrices.", "10x fewer trainable parameters"),
        ("QLoRA", "QLoRA quantizes a pretrained model to 4-bit NormalFloat and backpropagates through it into LoRA adapters.", "4-bit NormalFloat"),
        ("DPO", "Direct Preference Optimization optimizes a policy directly on human preference pairs without a separate reward model.", "no separate reward model"),
        ("RLHF", "Reinforcement Learning from Human Feedback trains a reward model and optimizes the policy with PPO.", "PPO"),
        ("PEFT", "Parameter-Efficient Fine-Tuning updates only a small subset of parameters while keeping most weights frozen.", "small subset of parameters"),
    ]
    items = []
    for idx in range(n):
        name, excerpt, key_fact = topics[idx % len(topics)]
        items.append({
            "id": f"p13_json_{idx:02d}",
            "benchmark": "project13_json_grounding",
            "protocol": "structured_json_and_grounding",
            "prompt": (
                f"Read the excerpt and return ONLY valid JSON with keys: method, summary, evidence_quote.\n"
                f"Excerpt ({name}, Case {idx + 1}): {excerpt}"
            ),
            "expected_method": name,
            "expected_evidence": key_fact,
            "scoring_rule": "json_and_grounding",
        })
    return items


def build_all(output_path: Path, p11_path: Path) -> Dict[str, Any]:
    suite = {
        "seed": SEED,
        "benchmarks": {
            "gsm8k": {"source": "openai/gsm8k (main/test)", "license": "MIT", "items": build_gsm8k(20)},
            "mmlu": {"source": "cais/mmlu (all/test)", "license": "MIT", "items": build_mmlu(20)},
            "arc_challenge": {"source": "allenai/ai2_arc (ARC-Challenge/test)", "license": "CC-BY-SA-4.0", "items": build_arc_challenge(20)},
            "ifeval": {"source": "google/IFEval (default/train)", "license": "Apache-2.0", "items": build_ifeval(20)},
            "truthfulqa": {"source": "truthfulqa/truthful_qa (multiple_choice/validation)", "license": "Apache-2.0", "items": build_truthfulqa(20)},
            "hellaswag": {"source": "Rowan/hellaswag (default/validation)", "license": "MIT", "items": build_hellaswag(20)},
            "project11_proprietary": {"source": "data/questions_v1.json", "license": "Internal", "items": build_proprietary_p11(p11_path)},
            "project13_json_grounding": {"source": "Synthetic scientific excerpts", "license": "Internal", "items": build_structured_json_p13(20)},
        },
        "blocked_benchmarks": {
            "gpqa_diamond": "HTTP 401 Unauthorized on Idavidrein/gpqa (gated dataset requiring HuggingFace auth/license acceptance).",
            "humaneval": "Deferred per security policy (arbitrary model-generated code execution).",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    return suite


if __name__ == "__main__":
    out = Path("data/suites/suite_v1.json")
    s = build_all(out, Path("data/questions_v1.json"))
    for k, v in s["benchmarks"].items():
        print(f"{k}: {len(v['items'])} items ({v['source']})")
