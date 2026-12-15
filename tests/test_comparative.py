"""Regression tests for Project 11 comparative benchmark scoring and checkpointing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmark_lab.comparative import load_completed_keys, score_item


class TestComparativeScoringAndCheckpoint(unittest.TestCase):
    def test_mcq_letter_scoring(self) -> None:
        item = {"scoring_rule": "mcq_letter", "expected": "B"}
        self.assertTrue(score_item(item, "B")["correct"])
        self.assertTrue(score_item(item, "B")["format_ok"])
        self.assertTrue(score_item(item, "The answer is B.")["correct"])
        self.assertFalse(score_item(item, "The answer is B.")["format_ok"])
        self.assertFalse(score_item(item, "A")["correct"])

    def test_json_and_grounding_scoring(self) -> None:
        item = {"scoring_rule": "json_and_grounding", "expected_evidence": "4-bit NormalFloat"}
        good = json.dumps({"method": "QLoRA", "summary": "Uses 4-bit NormalFloat", "evidence_quote": "4-bit NormalFloat"})
        self.assertTrue(score_item(item, good)["correct"])
        ungrounded = json.dumps({"method": "QLoRA", "summary": "Quantizes weights", "evidence_quote": "8-bit"})
        res_ungrounded = score_item(item, ungrounded)
        self.assertTrue(res_ungrounded["format_ok"])
        self.assertFalse(res_ungrounded["correct"])
        self.assertFalse(score_item(item, "not json")["format_ok"])

    def test_checkpoint_load_completed_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ckpt.jsonl"
            p.write_text(
                json.dumps({"model": "gemma4:e4b-it-qat", "item_id": "gsm8k_00"}) + "\n",
                encoding="utf-8",
            )
            keys = load_completed_keys(p)
            self.assertEqual(keys, {("gemma4:e4b-it-qat", "gsm8k_00")})

    def test_gsm8k_final_answer_scoring(self) -> None:
        item = {"scoring_rule": "numeric_final_answer", "expected": "48"}
        res = score_item(
            item,
            "Number of schools: 4\n*   Total people: $12 \\times 4 = 48$ people\n\nFinal Answer: 48",
        )
        self.assertTrue(res["correct"])
        self.assertTrue(res["format_ok"])


if __name__ == "__main__":
    unittest.main()
