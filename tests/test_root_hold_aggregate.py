# -*- coding: utf-8 -*-
"""CPU test for the paired-hold aggregate (regression: it once returned 0).

Loads ``scripts/validate_root_hold.py`` by path (no mjlab at import time).

Run:
    python -m unittest tests.test_root_hold_aggregate -v
"""

import importlib.util
import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "validate_root_hold.py"


def load_module():
    name = "validate_root_hold_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class AggregatePairsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_three_seed_counts(self):
        pairs = [
            {"n": 51, "new_only_held": 5, "old_only_held": 2},
            {"n": 51, "new_only_held": 0, "old_only_held": 2},
            {"n": 51, "new_only_held": 1, "old_only_held": 2},
        ]
        agg = self.mod.aggregate_pairs(pairs)
        self.assertEqual(agg["n"], 153)
        self.assertEqual(agg["new_only_held"], 6)
        self.assertEqual(agg["old_only_held"], 6)
        self.assertAlmostEqual(agg["delta"], 0.0)
        expected_ci = 1.96 * math.sqrt((6 + 6) / 153 ** 2)
        self.assertAlmostEqual(agg["ci95"], expected_ci, places=9)

    def test_asymmetric_counts(self):
        pairs = [
            {"n": 51, "new_only_held": 5, "old_only_held": 2},
            {"n": 51, "new_only_held": 6, "old_only_held": 2},
        ]
        agg = self.mod.aggregate_pairs(pairs)
        self.assertEqual(agg["n"], 102)
        self.assertEqual(agg["new_only_held"], 11)
        self.assertEqual(agg["old_only_held"], 4)
        self.assertAlmostEqual(agg["delta"], 7 / 102)
        expected_se = math.sqrt((15 - 49 / 102) / 102 ** 2)
        self.assertAlmostEqual(agg["ci95"], 1.96 * expected_se, places=9)

    def test_no_pairs(self):
        self.assertEqual(self.mod.aggregate_pairs([]), {"n": 0})

    def test_all_concordant(self):
        agg = self.mod.aggregate_pairs(
            [{"n": 40, "new_only_held": 0, "old_only_held": 0}])
        self.assertEqual(agg["n"], 40)
        self.assertAlmostEqual(agg["delta"], 0.0)
        self.assertAlmostEqual(agg["ci95"], 0.0)


if __name__ == "__main__":
    unittest.main()
