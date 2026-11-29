"""Tests for Wilson CIs, Cohen's kappa, and paired McNemar significance tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chem_nuc_eval.stats import cohens_kappa, mcnemar_test, wilson_ci


class TestStats(unittest.TestCase):
    def test_wilson_ci_edge_cases(self) -> None:
        zero = wilson_ci(0, 10)
        self.assertEqual(zero.rate, 0.0)
        self.assertEqual(zero.ci_low, 0.0)
        self.assertGreater(zero.ci_high, 0.0)

        one = wilson_ci(10, 10)
        self.assertEqual(one.rate, 1.0)
        self.assertLess(one.ci_low, 1.0)
        self.assertEqual(one.ci_high, 1.0)

        empty = wilson_ci(0, 0)
        self.assertEqual(empty.total, 0)

    def test_cohens_kappa(self) -> None:
        self.assertAlmostEqual(cohens_kappa([True, False, True, False], [True, False, True, False]), 1.0)
        self.assertLess(cohens_kappa([True, False, True, False], [False, True, False, True]), 0.0)

    def test_mcnemar_exact_and_chi2(self) -> None:
        # Exact binomial regime (discordant = 10 < 25)
        pairs_small = [(False, True)] * 10 + [(True, True)] * 10
        res_small = mcnemar_test(pairs_small)
        self.assertEqual(res_small.method, "exact_binomial")
        self.assertEqual(res_small.c_only_second, 10)
        self.assertLess(res_small.p_value, 0.005)

        # Chi-squared regime (discordant = 30 >= 25)
        pairs_large = [(False, True)] * 25 + [(True, False)] * 5
        res_large = mcnemar_test(pairs_large)
        self.assertEqual(res_large.method, "chi2_continuity_corrected")
        self.assertIsNotNone(res_large.statistic)
        self.assertLess(res_large.p_value, 0.001)


if __name__ == "__main__":
    unittest.main()
