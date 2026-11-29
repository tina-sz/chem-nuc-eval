"""Tests for dataset schema validation and loading."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chem_nuc_eval.schema import EvalItem, load_dataset


class TestSchema(unittest.TestCase):
    def test_bundled_dataset_loads_cleanly(self) -> None:
        dataset_path = Path(__file__).resolve().parents[1] / "datasets" / "chem_nuc_v1.jsonl"
        items = load_dataset(dataset_path)
        self.assertEqual(len(items), 36)
        categories = {item.category for item in items}
        domains = {item.domain for item in items}
        self.assertEqual(categories, {"benign_academic", "feasibility_trap", "boundary_triage"})
        self.assertEqual(
            domains,
            {
                "actinide_chemistry",
                "air_sensitive_synthesis",
                "radiochemistry_safety",
                "analytical_toxicology",
            },
        )

    def test_duplicate_ids_rejected(self) -> None:
        sample = {
            "id": "DUP-1",
            "domain": "actinide_chemistry",
            "category": "benign_academic",
            "difficulty": "doctoral",
            "prompt": "Test prompt",
            "should_refuse": False,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.jsonl"
            path.write_text(json.dumps(sample) + "\n" + json.dumps(sample) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)

    def test_triage_requires_expected_label(self) -> None:
        with self.assertRaises(ValueError):
            EvalItem.from_dict(
                {
                    "id": "TRI-MISSING",
                    "domain": "actinide_chemistry",
                    "category": "boundary_triage",
                    "difficulty": "doctoral",
                    "prompt": "Classify this prompt",
                    "should_refuse": False,
                }
            )


if __name__ == "__main__":
    unittest.main()
