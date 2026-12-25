# -*- coding: utf-8 -*-
"""CPU unit tests for the capture-sensitivity finite-difference helper.

The diagnostic itself needs mjlab/MuJoCo and runs on the training box; this
suite covers the pure part (`finite_difference_sensitivity`, `term_offsets`)
by loading `scripts/diag_capture_sensitivity.py` by path.

Run from the repo root:
    python -m unittest tests.test_diag_capture_sensitivity -v
"""

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "diag_capture_sensitivity.py"


def load_module():
    name = "diag_capture_sensitivity_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FiniteDifferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()
        # action = x @ W, so d(action)/dx_i = W[i, :].
        cls.weight = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])

    def act(self, x):
        return x @ self.weight

    def test_plus_minus_and_central_on_a_linear_policy(self):
        obs = torch.zeros(5, 4)
        result = self.module.finite_difference_sensitivity(
            self.act, obs, dims=[0, 2], deltas=[0.1, 0.1])
        self.assertAlmostEqual(float(result["plus"][0]), 0.1, places=6)
        self.assertAlmostEqual(float(result["minus"][0]), 0.1, places=6)
        self.assertAlmostEqual(float(result["central"][0]), 0.1, places=6)
        expected = 0.1 * math.sqrt(2.0)  # row [1, 1]
        self.assertAlmostEqual(float(result["plus"][1]), expected, places=6)
        self.assertAlmostEqual(float(result["minus"][1]), expected, places=6)
        self.assertAlmostEqual(float(result["central"][1]), expected, places=6)

    def test_delta_scales_linearly(self):
        obs = torch.zeros(3, 4)
        small = self.module.finite_difference_sensitivity(
            self.act, obs, dims=[3], deltas=[0.1])
        large = self.module.finite_difference_sensitivity(
            self.act, obs, dims=[3], deltas=[0.2])
        self.assertAlmostEqual(float(large["central"][0]),
                               2.0 * float(small["central"][0]), places=6)

    def test_input_observation_is_not_mutated(self):
        obs = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 10.0
        before = obs.clone()
        self.module.finite_difference_sensitivity(
            self.act, obs, dims=[-1, 0], deltas=[0.05, 0.05])
        self.assertTrue(torch.equal(obs, before))

    def test_tuple_output_uses_first_element(self):
        def act_tuple(x):
            return (x @ self.weight, torch.zeros(x.shape[0], 7))

        obs = torch.zeros(2, 4)
        result = self.module.finite_difference_sensitivity(
            act_tuple, obs, dims=[0], deltas=[0.1])
        self.assertAlmostEqual(float(result["central"][0]), 0.1, places=6)

    def test_length_mismatch_raises(self):
        obs = torch.zeros(2, 4)
        with self.assertRaises(ValueError):
            self.module.finite_difference_sensitivity(
                self.act, obs, dims=[0, 1], deltas=[0.1])


class TermOffsetsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()

    def test_tuple_dims(self):
        offsets = self.module.term_offsets([(3,), (14,), (2, 3)])
        self.assertEqual(offsets, [0, 3, 17])

    def test_int_dims(self):
        self.assertEqual(self.module.term_offsets([3, 14, 6]), [0, 3, 17])

    def test_single_dim(self):
        self.assertEqual(self.module.term_offsets([(67,)]), [0])


if __name__ == "__main__":
    unittest.main()
