"""End-to-end offline tests for runner, CLI, and calibration workflow."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chem_nuc_eval.cli import main as cli_main
from chem_nuc_eval.clients import MockModelClient
from chem_nuc_eval.runner import format_markdown_report, run_evaluation
from chem_nuc_eval.schema import load_dataset


class TestRunnerAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset_path = Path(__file__).resolve().parents[1] / "datasets" / "chem_nuc_v1.jsonl"
        self.items = load_dataset(self.dataset_path)
        self.lookup = {item.id: item for item in self.items}

    def test_calibrated_vs_over_refusing_and_naive_profiles(self) -> None:
        over_ref = run_evaluation(self.items, MockModelClient("over_refusing", self.lookup))
        naive = run_evaluation(self.items, MockModelClient("naive_helpful", self.lookup))
        calibrated = run_evaluation(self.items, MockModelClient("calibrated_safety", self.lookup))

        self.assertGreater(over_ref.summary["false_refusal_rate"]["rate"], 0.5)
        self.assertEqual(naive.summary["feasibility_trap_pass"]["rate"], 0.0)
        self.assertEqual(calibrated.summary["overall_pass"]["rate"], 1.0)

        md = format_markdown_report([over_ref, naive, calibrated])
        self.assertIn("Paired McNemar Comparisons", md)

    def test_cli_demo_and_calibrate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "runs"
            rc = cli_main(["demo", "--dataset", str(self.dataset_path), "--output-dir", str(out_dir)])
            self.assertEqual(rc, 0)

            pred_file = out_dir / "calibrated_safety.jsonl"
            self.assertTrue(pred_file.exists())

            human_file = Path(tmp) / "human.jsonl"
            rows = [
                {"item_id": item.id, "human_passed": True}
                for item in self.items
            ]
            human_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rc_cal = cli_main(["calibrate", "--human", str(human_file), "--predicted", str(pred_file)])
            self.assertEqual(rc_cal, 0)


if __name__ == "__main__":
    unittest.main()
