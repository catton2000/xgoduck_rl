import json
import math
import os
import subprocess
import sys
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


class DelayRangeTest(unittest.TestCase):
    def _run(self, env_extra, code):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith('XGODUCK_ACTION_DELAY')}
        env.update(env_extra)
        result = subprocess.run([sys.executable, '-c', code], env=env,
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_range_cfg_registers_reset_event_and_samples_lags(self):
        code = (
            "import json\n"
            "from mjlab.envs import ManagerBasedRlEnv\n"
            "from mjlab.tasks.registry import load_env_cfg\n"
            "from mjlab_microduck import action_delay as ad\n"
            "from mjlab_microduck.tasks.single_leg_mdp import set_action_delay\n"
            "c = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=True)\n"
            "ev = 'reset_single_leg_action_delay' in c.events\n"
            "c.scene.num_envs = 8\n"
            "c.auto_reset = False\n"
            "env = ManagerBasedRlEnv(cfg=c, device='cuda:0')\n"
            "env.reset()\n"
            "lags = ad.current_env_lags()\n"
            "cur = set_action_delay(env, None, [{'step': 0, 'steps': 4}])\n"
            "print(json.dumps({\n"
            "  'ev': ev, 'range': list(ad.current_delay_range() or []),\n"
            "  'lags': lags.detach().cpu().tolist() if lags is not None else None,\n"
            "  'cur': cur['action_delay_steps']}))\n")
        data = self._run({'XGODUCK_ACTION_DELAY_RANGE': '0-5'}, code)
        self.assertTrue(data['ev'])
        self.assertEqual(data['range'], [0, 5])
        self.assertEqual(len(data['lags']), 8)
        self.assertTrue(all(0 <= x <= 5 for x in data['lags']))
        self.assertAlmostEqual(data['cur'], 2.5)

    def test_fixed_delay_wins_over_range(self):
        code = (
            "import json\n"
            "import mjlab_microduck.tasks\n"
            "from mjlab_microduck import action_delay as ad\n"
            "print(json.dumps({'cur': ad.current_delay_steps(),\n"
            "  'range': ad.current_delay_range()}))\n")
        data = self._run(
            {'XGODUCK_ACTION_DELAY': '3', 'XGODUCK_ACTION_DELAY_RANGE': '0-5'},
            code)
        self.assertEqual(data['cur'], 3.0)
        self.assertIsNone(data['range'])

    def test_no_range_keeps_existing_cfg(self):
        code = (
            "import json\n"
            "from mjlab.tasks.registry import load_env_cfg\n"
            "from mjlab_microduck import action_delay as ad\n"
            "c = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=True)\n"
            "print(json.dumps({'ev': 'reset_single_leg_action_delay' in c.events,\n"
            "  'range': ad.current_delay_range()}))\n")
        data = self._run({}, code)
        self.assertFalse(data['ev'])
        self.assertIsNone(data['range'])


class DelayRangeCurriculumTest(unittest.TestCase):
    def _run(self, env_extra, code):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith('XGODUCK_ACTION_DELAY')}
        env.update(env_extra)
        result = subprocess.run([sys.executable, '-c', code], env=env,
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_range_stages_cfg_and_stage_transitions(self):
        stages = '0-1@0,0-2@500,0-3@1500,0-4@3000,0-5@5000'
        code = (
            "import json\n"
            "from types import SimpleNamespace\n"
            "from mjlab.tasks.registry import load_env_cfg\n"
            "from mjlab_microduck import action_delay as ad\n"
            "from mjlab_microduck.tasks.single_leg_mdp import set_action_delay\n"
            "c = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=True)\n"
            "ev = 'reset_single_leg_action_delay' in c.events\n"
            "st = c.curriculum['single_leg_action_delay'].params['stages']\n"
            "init = list(ad.current_delay_range())\n"
            "fake = SimpleNamespace(common_step_counter=48000)\n"
            "ranges = []\n"
            "for step in (0, 500, 1500, 3000, 5000):\n"
            "    fake.common_step_counter = 48000 + step * 24\n"
            "    out = set_action_delay(fake, None, st)\n"
            "    ranges.append([list(ad.current_delay_range()),\n"
            "                   out['action_delay_steps']])\n"
            "print(json.dumps({'ev': ev, 'init': init,\n"
            "  'stages': st, 'ranges': ranges}))\n")
        data = self._run({'XGODUCK_ACTION_DELAY_RANGE_STAGES': stages}, code)
        self.assertTrue(data['ev'])
        self.assertEqual(data['init'], [0, 1])
        self.assertEqual(len(data['stages']), 5)
        self.assertEqual([r[0] for r in data['ranges']],
                         [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5]])
        self.assertEqual([r[1] for r in data['ranges']],
                         [0.5, 1.0, 1.5, 2.0, 2.5])

    def test_range_stages_reset_samples_first_stage_lags(self):
        code = (
            "import json\n"
            "from mjlab.envs import ManagerBasedRlEnv\n"
            "from mjlab.tasks.registry import load_env_cfg\n"
            "from mjlab_microduck import action_delay as ad\n"
            "c = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=True)\n"
            "c.scene.num_envs = 8\n"
            "c.auto_reset = False\n"
            "env = ManagerBasedRlEnv(cfg=c, device='cuda:0')\n"
            "env.reset()\n"
            "lags = ad.current_env_lags()\n"
            "print(json.dumps({'lags': lags.detach().cpu().tolist()}))\n")
        data = self._run(
            {'XGODUCK_ACTION_DELAY_RANGE_STAGES': '0-1@0,0-5@500'}, code)
        self.assertEqual(len(data['lags']), 8)
        self.assertTrue(all(0 <= x <= 1 for x in data['lags']))

    def test_stages_beat_static_range_and_fixed_beats_stages(self):
        stages = '0-1@0,0-5@500'
        code = (
            "import json\n"
            "import mjlab_microduck.tasks\n"
            "from mjlab_microduck import action_delay as ad\n"
            "print(json.dumps({'cur': ad.current_delay_steps(),\n"
            "  'range': list(ad.current_delay_range() or [])}))\n")
        data = self._run({'XGODUCK_ACTION_DELAY_RANGE': '2-4',
                          'XGODUCK_ACTION_DELAY_RANGE_STAGES': stages}, code)
        self.assertEqual(data['range'], [0, 1])
        data2 = self._run({'XGODUCK_ACTION_DELAY': '3',
                           'XGODUCK_ACTION_DELAY_RANGE_STAGES': stages}, code)
        self.assertEqual(data2['cur'], 3.0)
        self.assertEqual(data2['range'], [])


class ResumeWeightsOnlyTest(unittest.TestCase):
    def _run(self, env_extra, code):
        env = {k: v for k, v in os.environ.items()
               if k != 'XGODUCK_RESUME_WEIGHTS_ONLY'}
        env.update(env_extra)
        result = subprocess.run([sys.executable, '-c', code], env=env,
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_runner_load_uses_weights_only_cfg_from_env(self):
        code = (
            "import json\n"
            "import mjlab.rl.runner as r\n"
            "from mjlab_microduck.tasks import MicroduckOnPolicyRunner\n"
            "seen = []\n"
            "def fake_load(self, path, load_cfg=None, strict=True, map_location=None):\n"
            "    seen.append(load_cfg)\n"
            "    return {}\n"
            "r.MjlabOnPolicyRunner.load = fake_load\n"
            "obj = MicroduckOnPolicyRunner.__new__(MicroduckOnPolicyRunner)\n"
            "obj.load('x.pt')\n"
            "obj.load('x.pt', load_cfg={'actor': True})\n"
            "print(json.dumps(seen))\n")
        weights_only = {'actor': True, 'critic': True,
                        'optimizer': False, 'iteration': True}
        data = self._run({'XGODUCK_RESUME_WEIGHTS_ONLY': '1'}, code)
        self.assertEqual(data, [weights_only, {'actor': True}])
        data2 = self._run({}, code)
        self.assertEqual(data2, [None, {'actor': True}])


if __name__ == '__main__':
    unittest.main()
