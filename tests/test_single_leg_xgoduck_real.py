import json
import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'src/mjlab_microduck/tasks/single_leg_reference_xgoduck.json'


class ReferenceTest(unittest.TestCase):
    def test_reference_is_xgoduck_and_within_the_support_yaw_range(self):
        data = json.loads(REF.read_text(encoding='utf-8'))
        for side in ('left', 'right'):
            self.assertEqual(len(data[side]['joint_overrides']), 14)
        right_yaw = math.degrees(data['right']['joint_overrides']['9'])
        left_yaw = math.degrees(data['left']['joint_overrides']['0'])
        self.assertLessEqual(right_yaw, 12.605)
        self.assertGreaterEqual(left_yaw, -12.605)
        self.assertGreaterEqual(right_yaw, -25.79)
        self.assertLessEqual(left_yaw, 25.79)
        self.assertAlmostEqual(data['right']['trunk_z'], 0.152730, places=4)
        self.assertAlmostEqual(data['left']['trunk_z'], 0.152519, places=4)
        self.assertAlmostEqual(data['right']['root_roll_deg'], 28.544, places=1)
        self.assertAlmostEqual(data['left']['root_roll_deg'], -28.555, places=1)


class TaskConfigTest(unittest.TestCase):
    def test_real_task_uses_the_xgoduck_reference_and_widens_tilt(self):
        from mjlab.tasks.registry import load_env_cfg
        cfg = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=True)
        reset = cfg.events['reset_single_leg_stance'].params
        self.assertTrue(str(reset['reference_path']).endswith(
            'single_leg_reference_xgoduck.json'))
        hold = cfg.rewards['single_leg_hold'].params
        self.assertTrue(str(hold['reference_path']).endswith(
            'single_leg_reference_xgoduck.json'))
        tilt = cfg.rewards['tilt'].params
        self.assertEqual(tilt['deadband_deg'], 34.0)
        self.assertEqual(tilt['full_scale_deg'], 44.0)
        self.assertNotIn('return_upright', cfg.rewards)

    def test_real_train_cfg_retunes_every_tilt_gate(self):
        from mjlab.tasks.registry import load_env_cfg
        train = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=False)
        self.assertEqual(train.rewards['single_leg_hold'].params['max_tilt_deg'], 44.0)
        self.assertIn('single_leg_swing_contact', train.terminations)
        self.assertIn('reset_single_leg_swing_state', train.events)
        for name in ('swing_foot_clear', 'com_over_support',
                     'swing_force_relief', 'support_foot_still'):
            self.assertEqual(train.rewards[name].params['upright_deg'], 34.0)
            self.assertEqual(train.rewards[name].params['fallen_deg'], 50.0)
        self.assertEqual(train.rewards['single_leg_stillness'].params['tilt_full_deg'], 34.0)
        self.assertEqual(train.rewards['capture_margin'].params['deadband_m'],
                         0.004)
        play = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=True)
        self.assertNotIn('single_leg_swing_contact', play.terminations)
        self.assertNotIn('reset_single_leg_swing_state', play.events)

    def test_real_task_hold_z_comes_from_the_reference(self):
        from mjlab.tasks.registry import load_env_cfg
        from mjlab_microduck.tasks.single_leg_mdp import _hold_z_targets
        cfg = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=False)
        hold = cfg.rewards['single_leg_hold'].params
        self.assertTrue(str(hold['reference_path']).endswith(
            'single_leg_reference_xgoduck.json'))
        left_z, right_z = _hold_z_targets(hold['reference_path'])
        self.assertAlmostEqual(right_z, 0.152730, places=6)
        self.assertAlmostEqual(left_z, 0.152519, places=6)

    def test_old_task_keeps_the_default_reference(self):
        from mjlab.tasks.registry import load_env_cfg
        cfg = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck', play=True)
        reset = cfg.events['reset_single_leg_stance'].params
        self.assertTrue(str(reset['reference_path']).endswith('single_leg_reference.json'))
        self.assertEqual(cfg.rewards['tilt'].params['deadband_deg'], 24.0)
        self.assertIn('return_upright', cfg.rewards)

    def test_env_builds_resets_to_the_pose_and_steps(self):
        import torch
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.tasks.registry import load_env_cfg
        from mjlab_microduck.tasks import single_leg_mdp as mdp

        cfg = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=True)
        cfg.scene.num_envs = 8
        cfg.auto_reset = False
        env = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
        env.reset()
        asset = env.scene['robot']
        names = list(asset.joint_names)
        pol2asset = [names.index(n) for n in mdp.POLICY_JOINT_NAMES]
        data = json.loads(REF.read_text(encoding='utf-8'))
        joints = asset.data.joint_pos[:, pol2asset].cpu().numpy()
        for side in ('right', 'left'):
            target = np.array([data[side]['joint_overrides'][str(i)] for i in range(14)])
            err = np.abs(joints - target).max(axis=1)
            self.assertLess(float(err.min()), 0.05,
                            f'no env reset to the {side} reference pose')
        action = torch.zeros((cfg.scene.num_envs, 14), device=env.device)
        for _ in range(10):
            env.step(action)
        self.assertTrue(bool(torch.isfinite(asset.data.joint_pos).all()))

    def test_reference_reset_noise_stays_inside_joint_limits(self):
        import torch
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.managers import SceneEntityCfg
        from mjlab.tasks.registry import load_env_cfg
        from mjlab_microduck.tasks import single_leg_mdp as mdp

        cfg = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=True)
        cfg.scene.num_envs = 8
        cfg.auto_reset = False
        env = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
        env.reset()
        asset = env.scene['robot']
        names = list(asset.joint_names)
        pol2asset = [names.index(n) for n in mdp.POLICY_JOINT_NAMES]
        env_ids = torch.arange(cfg.scene.num_envs, device=env.device)
        # Several reference joints sit on the hard limit; the default noise
        # must not start episodes beyond the limit.
        mdp.reset_to_single_leg_stance(
            env, env_ids, fraction=1.0, joint_noise_rad=0.035,
            tilt_noise_deg=0.0, asset_cfg=SceneEntityCfg('robot'),
            reference_path=str(REF))
        q = asset.data.joint_pos[:, pol2asset]
        lim = asset.data.joint_pos_limits[:, pol2asset]
        beyond = (q < lim[:, :, 0] - 1e-5) | (q > lim[:, :, 1] + 1e-5)
        self.assertFalse(
            bool(beyond.any()),
            'reset noise pushed a policy joint beyond its hard limit')


if __name__ == '__main__':
    unittest.main()
