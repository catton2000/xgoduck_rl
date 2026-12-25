# -*- coding: utf-8 -*-
"""Unit tests for the clean-stance metric (Task 4), CPU-only.

The metric lives at the top of ``scripts/eval_clean_stance.py`` as a pure
torch layer so it can be loaded here by file path (no mjlab import at module
import time). Definition under test:

A step is clean iff the swing foot carries < 1 N, the trunk tilt is
< 25 deg, |trunk_z - hold_z_target| <= 0.015 m, and the capture-point margin
to the support polygon is > 0. An env is clean iff EVERY step of the hold
window is clean. All gates fail CLOSED on non-finite inputs: a NaN force,
tilt, height or margin violates its own gate and also records the
`nonfinite` root-cause reason.

Run from the repo root:
    python -m unittest tests.test_clean_stance_metric -v
"""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_clean_stance.py"


def load_module():
    """Load the eval script from its file path (no mjlab at import time)."""
    name = "eval_clean_stance_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def traces(steps, num_envs, force=0.0, tilt=20.0, z=0.1371, margin=0.010):
    """Constant (T, N) traces that are clean at the default thresholds."""
    shape = (steps, num_envs)
    return {
        "swing_force_n": torch.full(shape, float(force), dtype=torch.float32),
        "tilt_deg": torch.full(shape, float(tilt), dtype=torch.float32),
        "trunk_z": torch.full(shape, float(z), dtype=torch.float32),
        "margin": torch.full(shape, float(margin), dtype=torch.float32),
        "hold_z_target": torch.full((num_envs,), float(z), dtype=torch.float32),
    }


class CleanStanceMetricTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()

    def score(self, data, **kwargs):
        return self.module.score_hold_window(
            data["swing_force_n"],
            data["tilt_deg"],
            data["trunk_z"],
            data["hold_z_target"],
            data["margin"],
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Baseline: a constant clean trace is clean on every env.
    # ------------------------------------------------------------------
    def test_all_clean_trace_scores_one(self):
        score = self.score(traces(steps=8, num_envs=4))
        self.assertEqual(score["num_envs"], 4)
        self.assertEqual(score["num_steps"], 8)
        self.assertAlmostEqual(score["clean_rate"], 1.0)
        self.assertEqual(score["clean_count"], 4)
        self.assertTrue(bool(score["clean_mask"].all()))
        for gate in self.module.GATE_NAMES:
            self.assertEqual(score["failure_counts"][gate], 0)
        self.assertEqual(score["failure_counts"]["any"], 0)

    # ------------------------------------------------------------------
    # One failure per gate: a SINGLE bad step makes the whole env unclean.
    # ------------------------------------------------------------------
    def _assert_single_gate_failure(self, data, gate):
        score = self.score(data)
        mask = score["clean_mask"]
        self.assertFalse(bool(mask[0]), msg=f"{gate}: env 0 should be unclean")
        self.assertTrue(bool(mask[1]), msg=f"{gate}: env 1 should stay clean")
        self.assertEqual(score["failure_counts"][gate], 1,
                         msg=f"{gate}: exactly one env failed this gate")
        for other in self.module.GATE_NAMES:
            if other != gate:
                self.assertEqual(score["failure_counts"][other], 0,
                                 msg=f"{gate}: gate {other} should not fire")
        self.assertEqual(score["failure_counts"]["any"], 1)

    def test_single_grazing_step_fails_the_env(self):
        data = traces(steps=10, num_envs=2)
        data["swing_force_n"][4, 0] = 3.0          # one loaded swing-foot step
        self._assert_single_gate_failure(data, "swing_contact")

    def test_single_tilt_spike_fails_the_env(self):
        data = traces(steps=10, num_envs=2)
        data["tilt_deg"][7, 0] = 50.0
        self._assert_single_gate_failure(data, "tilt")

    def test_single_height_excursion_fails_the_env(self):
        data = traces(steps=10, num_envs=2)
        data["trunk_z"][2, 0] = data["hold_z_target"][0] + 0.040
        self._assert_single_gate_failure(data, "height")

    def test_single_negative_margin_step_fails_the_env(self):
        data = traces(steps=10, num_envs=2)
        data["margin"][5, 0] = -0.002
        self._assert_single_gate_failure(data, "margin")

    def test_one_bad_step_among_many_clean_ones_still_fails(self):
        """The predicate is per-step AND over the window, not a mean."""
        data = traces(steps=200, num_envs=1)
        data["swing_force_n"][199, 0] = 1.5
        score = self.score(data)
        self.assertFalse(bool(score["clean_mask"][0]))
        self.assertAlmostEqual(score["clean_rate"], 0.0)

    # ------------------------------------------------------------------
    # Boundary cases at each threshold.
    # ------------------------------------------------------------------
    def test_force_boundary_099_passes_101_fails(self):
        data = traces(steps=3, num_envs=2)
        data["swing_force_n"][:, 0] = 0.99
        data["swing_force_n"][:, 1] = 1.01
        score = self.score(data)
        self.assertTrue(bool(score["clean_mask"][0]))
        self.assertFalse(bool(score["clean_mask"][1]))
        self.assertEqual(score["failure_counts"]["swing_contact"], 1)

    def test_tilt_boundary_just_below_passes_above_fails(self):
        limit = self.module.TILT_MAX_DEG
        self.assertEqual(limit, 42.0)
        data = traces(steps=3, num_envs=2)
        data["tilt_deg"][:, 0] = limit - 0.1
        data["tilt_deg"][:, 1] = limit + 0.1
        score = self.score(data)
        self.assertTrue(bool(score["clean_mask"][0]))
        self.assertFalse(bool(score["clean_mask"][1]))
        self.assertEqual(score["failure_counts"]["tilt"], 1)

    def test_height_boundary_just_below_passes_above_fails(self):
        data = traces(steps=3, num_envs=2)
        target = data["hold_z_target"]
        data["trunk_z"][:, 0] = target[0] + 0.014
        data["trunk_z"][:, 1] = target[1] + 0.016
        score = self.score(data)
        self.assertTrue(bool(score["clean_mask"][0]))
        self.assertFalse(bool(score["clean_mask"][1]))
        self.assertEqual(score["failure_counts"]["height"], 1)

    def test_height_boundary_is_symmetric_below_target(self):
        data = traces(steps=3, num_envs=2)
        target = data["hold_z_target"]
        data["trunk_z"][:, 0] = target[0] - 0.014
        data["trunk_z"][:, 1] = target[1] - 0.016
        score = self.score(data)
        self.assertTrue(bool(score["clean_mask"][0]))
        self.assertFalse(bool(score["clean_mask"][1]))

    def test_margin_zero_is_outside_and_fails(self):
        """Clean requires margin > 0 strictly; margin == 0 is the boundary."""
        data = traces(steps=3, num_envs=2)
        data["margin"][:, 0] = 0.0
        data["margin"][:, 1] = 1e-6
        score = self.score(data)
        self.assertFalse(bool(score["clean_mask"][0]))
        self.assertTrue(bool(score["clean_mask"][1]))
        self.assertEqual(score["failure_counts"]["margin"], 1)

    def test_non_default_thresholds_are_honoured(self):
        # tilt 45 > default 42, so the strict run fails the tilt gate; the
        # loose run only passes if the tilt_max_deg override is honoured.
        data = traces(steps=3, num_envs=1, force=1.5, tilt=45.0,
                      margin=-0.001)
        data["trunk_z"][:] = data["hold_z_target"][0] + 0.02
        strict = self.score(data)
        self.assertFalse(bool(strict["clean_mask"][0]))
        loose = self.score(
            data, force_max_n=2.0, tilt_max_deg=50.0, z_tol=0.03,
            margin_min=-0.01,
        )
        self.assertTrue(bool(loose["clean_mask"][0]))

    # ------------------------------------------------------------------
    # Fail closed on non-finite inputs (solver blow-up must not read clean).
    # A NaN step records `nonfinite` AND the gate(s) it poisoned.
    # ------------------------------------------------------------------
    def test_all_nan_trace_is_not_clean(self):
        data = traces(steps=5, num_envs=2)
        for key in ("swing_force_n", "tilt_deg", "trunk_z", "margin"):
            data[key][:] = float("nan")
        score = self.score(data)
        self.assertEqual(score["clean_rate"], 0.0)
        self.assertEqual(score["clean_count"], 0)
        for gate in self.module.GATE_NAMES:
            self.assertEqual(score["failure_counts"][gate], 2,
                             msg=f"{gate}: NaN must fail the gate closed")
        self.assertEqual(
            score["failure_counts"][self.module.NONFINITE_REASON], 2)
        self.assertEqual(score["failure_counts"]["any"], 2)

    def test_single_nan_step_fails_the_env(self):
        data = traces(steps=10, num_envs=2)
        data["swing_force_n"][3, 0] = float("nan")
        score = self.score(data)
        self.assertFalse(bool(score["clean_mask"][0]))
        self.assertTrue(bool(score["clean_mask"][1]))
        self.assertEqual(score["failure_counts"]["swing_contact"], 1)
        self.assertEqual(
            score["failure_counts"][self.module.NONFINITE_REASON], 1)
        self.assertEqual(score["failure_counts"]["any"], 1)

    def test_nan_in_margin_only_fails_margin(self):
        data = traces(steps=6, num_envs=2)
        data["margin"][2, 0] = float("nan")
        score = self.score(data)
        self.assertFalse(bool(score["clean_mask"][0]))
        self.assertTrue(bool(score["clean_mask"][1]))
        self.assertEqual(score["failure_counts"]["margin"], 1)
        self.assertEqual(
            score["failure_counts"][self.module.NONFINITE_REASON], 1)
        for other in ("swing_contact", "tilt", "height"):
            self.assertEqual(score["failure_counts"][other], 0,
                             msg=f"only margin should fail, not {other}")

    def test_nan_in_height_only_fails_height(self):
        data = traces(steps=6, num_envs=2)
        data["trunk_z"][2, 0] = float("nan")
        score = self.score(data)
        self.assertFalse(bool(score["clean_mask"][0]))
        self.assertTrue(bool(score["clean_mask"][1]))
        self.assertEqual(score["failure_counts"]["height"], 1)
        self.assertEqual(
            score["failure_counts"][self.module.NONFINITE_REASON], 1)
        for other in ("swing_contact", "tilt", "margin"):
            self.assertEqual(score["failure_counts"][other], 0,
                             msg=f"only height should fail, not {other}")

    def test_nan_in_tilt_only_fails_tilt(self):
        data = traces(steps=6, num_envs=2)
        data["tilt_deg"][2, 0] = float("nan")
        score = self.score(data)
        self.assertFalse(bool(score["clean_mask"][0]))
        self.assertTrue(bool(score["clean_mask"][1]))
        self.assertEqual(score["failure_counts"]["tilt"], 1)
        self.assertEqual(
            score["failure_counts"][self.module.NONFINITE_REASON], 1)
        for other in ("swing_contact", "height", "margin"):
            self.assertEqual(score["failure_counts"][other], 0,
                             msg=f"only tilt should fail, not {other}")

    # ------------------------------------------------------------------
    # Per-side aggregation: envs 0..n/2-1 are right support, the rest left.
    # ------------------------------------------------------------------
    def test_side_support_mask(self):
        mask = self.module.side_support_mask(6)
        self.assertEqual(mask.tolist(),
                         [True, True, True, False, False, False])
        self.assertTrue(torch.equal(
            self.module.side_support_mask(5),
            torch.tensor([True, True, False, False, False])))

    def test_per_side_rates_and_failure_breakdown(self):
        # 6 envs -> right = 0,1,2; left = 3,4,5.
        n = 6
        data = traces(steps=4, num_envs=n)
        data["swing_force_n"][1, 1] = 2.0     # right, grazing
        data["tilt_deg"][2, 2] = 45.0         # right, tilt
        data["trunk_z"][0, 4] = data["hold_z_target"][4] + 0.05  # left, height
        data["margin"][3, 5] = -0.003         # left, margin
        # env 0 (right) and env 3 (left) stay clean.
        score = self.score(data, sides=self.module.side_support_mask(n))

        self.assertAlmostEqual(score["clean_rate"], 2.0 / 6.0)
        self.assertAlmostEqual(score["clean_rate_by_side"]["right"], 1.0 / 3.0)
        self.assertAlmostEqual(score["clean_rate_by_side"]["left"], 1.0 / 3.0)

        self.assertEqual(score["failure_counts"]["swing_contact"], 1)
        self.assertEqual(score["failure_counts"]["tilt"], 1)
        self.assertEqual(score["failure_counts"]["height"], 1)
        self.assertEqual(score["failure_counts"]["margin"], 1)
        self.assertEqual(score["failure_counts"]["any"], 4)

        right = score["failure_counts_by_side"]["right"]
        left = score["failure_counts_by_side"]["left"]
        self.assertEqual(right["swing_contact"], 1)
        self.assertEqual(right["tilt"], 1)
        self.assertEqual(right["height"], 0)
        self.assertEqual(right["any"], 2)
        self.assertEqual(left["swing_contact"], 0)
        self.assertEqual(left["height"], 1)
        self.assertEqual(left["margin"], 1)
        self.assertEqual(left["any"], 2)

    def test_side_rates_are_not_the_overall_rate_when_sides_differ(self):
        # 4 envs -> right 0,1; left 2,3. Only env 0 is clean: 1/2 vs 0/2.
        n = 4
        data = traces(steps=3, num_envs=n)
        data["tilt_deg"][:, 1] = 50.0
        data["tilt_deg"][:, 2] = 50.0
        data["tilt_deg"][:, 3] = 50.0
        score = self.score(data, sides=self.module.side_support_mask(n))
        self.assertAlmostEqual(score["clean_rate"], 1.0 / 4.0)
        self.assertAlmostEqual(score["clean_rate_by_side"]["right"], 0.5)
        self.assertAlmostEqual(score["clean_rate_by_side"]["left"], 0.0)

    # ------------------------------------------------------------------
    # First-violation analysis (time to the first failed gate).
    # ------------------------------------------------------------------
    def _violations(self, steps, num_envs):
        return {
            gate: torch.zeros(steps, num_envs, dtype=torch.bool)
            for gate in self.module.GATE_NAMES
        }

    def test_first_violation_none_returns_hold_s(self):
        analysis = self.module.first_violation_analysis(
            self._violations(10, 2), hold_s=4.0,
            sides=torch.tensor([True, False]))
        self.assertEqual(analysis["per_env"]["first_step"], [10, 10])
        self.assertEqual(analysis["per_env"]["first_time_s"], [4.0, 4.0])
        self.assertEqual(analysis["per_env"]["first_gate"], ["none", "none"])
        overall = analysis["overall"]
        self.assertEqual(overall["first_gate_counts"]["none"], 2)
        self.assertAlmostEqual(
            overall["time_to_first_violation_s"]["mean"], 4.0)
        self.assertAlmostEqual(
            overall["time_to_first_violation_s"]["median"], 4.0)

    def test_first_violation_single_early_violation(self):
        violations = self._violations(10, 2)
        violations["tilt"][2, 0] = True
        analysis = self.module.first_violation_analysis(
            violations, hold_s=4.0, sides=torch.tensor([True, False]))
        self.assertEqual(analysis["per_env"]["first_step"], [2, 10])
        self.assertAlmostEqual(analysis["per_env"]["first_time_s"][0], 0.8)
        self.assertAlmostEqual(analysis["per_env"]["first_time_s"][1], 4.0)
        self.assertEqual(analysis["per_env"]["first_gate"], ["tilt", "none"])
        self.assertEqual(analysis["by_side"]["right"]["first_gate_counts"]
                         ["tilt"], 1)
        self.assertEqual(analysis["by_side"]["right"]["first_gate_counts"]
                         ["none"], 0)
        self.assertEqual(analysis["by_side"]["left"]["first_gate_counts"]
                         ["none"], 1)
        self.assertAlmostEqual(
            analysis["by_side"]["right"]["time_to_first_violation_s"]["mean"],
            0.8)

    def test_first_violation_ties_use_gate_order(self):
        # swing_contact, tilt, height, margin: the earliest name wins.
        violations = self._violations(6, 2)
        violations["height"][0, 0] = True
        violations["margin"][0, 0] = True
        violations["tilt"][0, 1] = True
        violations["margin"][0, 1] = True
        analysis = self.module.first_violation_analysis(violations, hold_s=3.0)
        self.assertEqual(analysis["per_env"]["first_gate"],
                         ["height", "tilt"])
        self.assertEqual(analysis["per_env"]["first_step"], [0, 0])

    def test_first_violation_per_step_rates(self):
        violations = self._violations(4, 2)
        violations["tilt"][0, 0] = True
        violations["tilt"][1, 0] = True
        analysis = self.module.first_violation_analysis(violations, hold_s=4.0)
        self.assertEqual(analysis["per_step_violation_rate"]["tilt"],
                         [0.5, 0.5, 0.0, 0.0])
        self.assertEqual(analysis["per_step_violation_rate"]["any"],
                         [0.5, 0.5, 0.0, 0.0])
        for gate in ("swing_contact", "height", "margin"):
            self.assertEqual(analysis["per_step_violation_rate"][gate],
                             [0.0, 0.0, 0.0, 0.0])

    def test_first_violation_per_side_aggregation(self):
        # 4 envs -> right 0,1; left 2,3. T=4, hold 4 s -> 1 s per step.
        violations = self._violations(4, 4)
        violations["swing_contact"][1, 0] = True
        violations["tilt"][1, 1] = True
        violations["margin"][3, 2] = True
        sides = self.module.side_support_mask(4)
        analysis = self.module.first_violation_analysis(
            violations, hold_s=4.0, sides=sides)
        right = analysis["by_side"]["right"]
        left = analysis["by_side"]["left"]
        self.assertEqual(right["envs"], 2)
        self.assertEqual(left["envs"], 2)
        self.assertAlmostEqual(
            right["time_to_first_violation_s"]["mean"], 1.0)
        self.assertEqual(right["first_gate_counts"]["swing_contact"], 1)
        self.assertEqual(right["first_gate_counts"]["tilt"], 1)
        self.assertAlmostEqual(
            left["time_to_first_violation_s"]["mean"], 3.5)
        self.assertEqual(left["first_gate_counts"]["margin"], 1)
        self.assertEqual(left["first_gate_counts"]["none"], 1)

    def test_first_violation_validates_inputs(self):
        violations = self._violations(3, 2)
        del violations["margin"]
        with self.assertRaises(ValueError):
            self.module.first_violation_analysis(violations, hold_s=1.0)
        violations = self._violations(3, 2)
        with self.assertRaises(ValueError):
            self.module.first_violation_analysis(
                violations, hold_s=1.0, sides=torch.tensor([True, True]))

    # ------------------------------------------------------------------
    # Stance hip-roll usage (soft/hard limit and roll at first violation).
    # ------------------------------------------------------------------
    def test_hip_roll_stats_soft_limit_and_first_violation(self):
        # T=4, N=2; right env0 sweeps through the soft limit, left env1 flat.
        hip = torch.tensor([
            [0.10, 0.20],
            [0.20, 0.20],
            [0.35, 0.20],
            [0.40, 0.20],
        ])
        root = torch.tensor([
            [0.01, -0.01],
            [-0.02, 0.01],
            [0.03, -0.01],
            [-0.04, 0.01],
        ])
        block = self.module.hip_roll_analysis(
            hip, root, first_step=[1, 4],
            sides=torch.tensor([True, False]))
        self.assertAlmostEqual(block["hard_limit_rad"], 0.38397)
        self.assertAlmostEqual(block["soft_limit_rad"],
                               self.module.HIP_ROLL_SOFT_LIMIT)
        right = block["by_side"]["right"]
        left = block["by_side"]["left"]
        self.assertAlmostEqual(
            right["hip_roll"]["mean_abs_rad"], (0.10 + 0.20 + 0.35 + 0.40) / 4)
        self.assertAlmostEqual(right["hip_roll"]["p90_abs_rad"], 0.385,
                               places=6)
        self.assertAlmostEqual(right["hip_roll"]["max_abs_rad"], 0.40)
        # |0.35| and |0.40| exceed 0.345573 -> 2 of 4 steps.
        self.assertAlmostEqual(
            right["hip_roll"]["fraction_steps_beyond_soft"], 0.5)
        self.assertAlmostEqual(
            left["hip_roll"]["fraction_steps_beyond_soft"], 0.0)
        self.assertAlmostEqual(right["root_roll"]["mean_abs_rad"], 0.025)
        self.assertAlmostEqual(right["root_roll"]["max_abs_rad"], 0.04)
        at_first = right["hip_roll_at_first_violation_rad"]
        self.assertEqual(at_first["count"], 1)
        self.assertAlmostEqual(at_first["mean"], 0.20)
        self.assertEqual(left["hip_roll_at_first_violation_rad"]["count"], 0)
        self.assertIsNone(left["hip_roll_at_first_violation_rad"]["mean"])
        # Pre-failure window: right env0 fails at step 1 -> only step 0;
        # left env1 never fails -> all four steps.
        pre_right = right["hip_roll_before_first_violation"]
        self.assertEqual(pre_right["steps"], 1)
        self.assertAlmostEqual(pre_right["mean_abs_rad"], 0.10)
        self.assertAlmostEqual(pre_right["fraction_steps_beyond_soft"], 0.0)
        pre_left = left["hip_roll_before_first_violation"]
        self.assertEqual(pre_left["steps"], 4)
        self.assertAlmostEqual(pre_left["mean_abs_rad"], 0.20)

    def test_hip_roll_overall_block_without_sides(self):
        hip = torch.full((3, 4), 0.30)
        root = torch.full((3, 4), 0.02)
        block = self.module.hip_roll_analysis(hip, root, first_step=[0, 0, 0, 0])
        self.assertEqual(block["overall"]["envs"], 4)
        self.assertAlmostEqual(block["overall"]["hip_roll"]["mean_abs_rad"], 0.30)
        self.assertAlmostEqual(
            block["overall"]["hip_roll"]["fraction_steps_beyond_soft"], 0.0)
        self.assertAlmostEqual(
            block["overall"]["hip_roll_at_first_violation_rad"]["mean"], 0.30)
        # Everyone fails at step 0: the pre-failure window is empty.
        self.assertEqual(
            block["overall"]["hip_roll_before_first_violation"]["steps"], 0)
        self.assertIsNone(
            block["overall"]["hip_roll_before_first_violation"]["mean_abs_rad"])

    def test_hip_roll_validates_shapes(self):
        with self.assertRaises(ValueError):
            self.module.hip_roll_analysis(
                torch.zeros(3, 2), torch.zeros(3, 3), first_step=[0, 0])
        with self.assertRaises(ValueError):
            self.module.hip_roll_analysis(
                torch.zeros(3, 2), torch.zeros(3, 2), first_step=[0, 0],
                sides=torch.tensor([True, True]))

    # ------------------------------------------------------------------
    # JSON output plumbing.
    # ------------------------------------------------------------------
    def test_scalar_summary_is_json_serialisable(self):
        score = self.score(traces(steps=3, num_envs=2),
                           sides=self.module.side_support_mask(2))
        summary = self.module.scalar_summary(score)
        text = json.dumps(summary)
        self.assertIn("clean_rate", text)
        self.assertNotIn("clean_mask", summary)
        self.assertNotIn("env_failure_masks", summary)
        self.assertNotIn("step_violations", summary)
        self.assertIn("step_violations", score)


if __name__ == "__main__":
    unittest.main()
