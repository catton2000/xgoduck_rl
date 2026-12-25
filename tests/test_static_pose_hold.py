import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import static_pose_hold_test as t  # noqa: E402

RECORD = ROOT / 'src/mjlab_microduck/tasks/static_balance_reference.json'


class StaticPoseHoldTest(unittest.TestCase):
    def test_load_pose_reads_soft_record_in_policy_order(self):
        pose = t.load_pose(RECORD, 'right')
        self.assertEqual(len(pose['joints_rad']), 14)
        self.assertAlmostEqual(pose['margin_mm'], 12.893808, places=3)
        self.assertAlmostEqual(pose['root_z_m'], 0.131147057, places=6)
        self.assertAlmostEqual(pose['root_roll_deg'], 33.915075, places=4)
        left = t.load_pose(RECORD, 'left')
        self.assertAlmostEqual(left['margin_mm'], 13.182539, places=3)
        self.assertAlmostEqual(left['root_roll_deg'], -33.522736, places=4)

    def test_pose_action_zero_at_home_and_one_rad_offset(self):
        home = np.zeros(14)
        np.testing.assert_allclose(t.pose_action(home, home, 1.0), 0.0)
        pose = np.zeros(14)
        pose[3] = 0.5
        action = t.pose_action(pose, home, 1.0)
        self.assertAlmostEqual(float(action[3]), 0.5)

    def test_hold_stats_reports_first_failure(self):
        samples = [
            dict(tilt_deg=10, margin_mm=5),
            dict(tilt_deg=50, margin_mm=2),
            dict(tilt_deg=30, margin_mm=-1),
        ]
        result = t.hold_stats(samples, hold_s=10.0)
        self.assertEqual(result['max_tilt_deg'], 50)
        self.assertEqual(result['first_failure'], 'tilt')


class QuatTest(unittest.TestCase):
    def test_roll_pitch_quaternion_matches_default_orientation(self):
        q = t.quat_from_roll_pitch(0.0, 0.0)
        np.testing.assert_allclose(q, [1.0, 0.0, 0.0, 0.0], atol=1e-12)
        q = t.quat_from_roll_pitch(90.0, 0.0)
        np.testing.assert_allclose(np.abs(q), [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0], atol=1e-9)

if __name__ == '__main__':
    unittest.main()
