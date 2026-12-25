import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import mjlab_microduck.tasks.single_leg_mdp as mdp


class SwingTerminationTest(unittest.TestCase):
    def run_forces(self, forces, lift=1.0, side=1.0, reset_at=None):
        cmd = torch.tensor([[lift, side, 0.0]])
        env = SimpleNamespace(
            step_dt=0.02,
            command_manager=SimpleNamespace(get_command=lambda name: cmd),
        )
        results = []
        with patch.object(mdp, '_foot_force_norm',
                          side_effect=[torch.tensor([[f, f]]) for f in forces]):
            for index, _ in enumerate(forces):
                if reset_at == index:
                    mdp.reset_single_leg_swing_state(env, torch.tensor([0]))
                results.append(bool(mdp.single_leg_swing_contact_hold(env)[0]))
        return results

    def test_arming_needs_a_clear_swing_foot(self):
        # 3 clear frames arm the term; the 5th consecutive contact then terminates.
        res = self.run_forces([0.0] * 3 + [0.6] * 10)
        self.assertEqual(res[:3], [False] * 3)
        self.assertFalse(res[6])
        self.assertTrue(res[7])

    def test_stand_reset_contact_never_terminates_before_a_lift(self):
        self.assertFalse(any(self.run_forces([0.6] * 20)))

    def test_lift_inactive_never_terminates(self):
        self.assertFalse(any(self.run_forces([0.0] * 3 + [0.6] * 20, lift=0.0)))

    def test_below_force_threshold_never_terminates(self):
        self.assertFalse(any(self.run_forces([0.4] * 20)))

    def test_contact_counter_resets_after_a_clear_frame(self):
        res = self.run_forces([0.0] * 3 + [0.6] * 4 + [0.0] + [0.6] * 8)
        self.assertFalse(any(res[:12]))
        self.assertTrue(res[12])

    def test_episode_reset_disarms(self):
        # Arm, contact a few frames, reset, then contact again: no termination.
        res = self.run_forces([0.0] * 3 + [0.6] * 13, reset_at=6)
        self.assertFalse(any(res))

    def test_left_support_uses_the_right_swing_foot(self):
        cmd = torch.tensor([[1.0, 0.0, 0.0]])
        env = SimpleNamespace(
            step_dt=0.02,
            command_manager=SimpleNamespace(get_command=lambda n: cmd),
        )
        forces = [[0.0, 0.0]] * 3 + [[0.0, 0.6]] * 10
        results = []
        with patch.object(mdp, '_foot_force_norm',
                          side_effect=[torch.tensor([f]) for f in forces]):
            for _ in forces:
                results.append(bool(mdp.single_leg_swing_contact_hold(env)[0]))
        self.assertTrue(results[7])


if __name__ == '__main__':
    unittest.main()
