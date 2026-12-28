import unittest


class MouthServoModelTest(unittest.TestCase):
    def test_single_leg_spec_adds_the_mouth_servo_to_the_head(self):
        import mjlab  # noqa: F401  (plugin loader imports the task package first)
        from mjlab_microduck.tasks import _single_leg_padded_spec
        jaw = _single_leg_padded_spec().body("jaw_soft")
        self.assertAlmostEqual(jaw.mass, 0.2239793417125023, places=9)
        self.assertAlmostEqual(jaw.ipos[0], -0.007492565718866692, places=9)
        self.assertAlmostEqual(jaw.ipos[1], 0.0034269820438017867, places=9)
        self.assertAlmostEqual(jaw.ipos[2], -0.023008928305936992, places=9)
        self.assertAlmostEqual(jaw.fullinertia[0], 0.00023769950020795016, places=12)

    def test_other_tasks_keep_the_symmetric_head(self):
        import mjlab  # noqa: F401
        from mjlab_microduck.robot.xgoduck_constants import get_sitstand_spec
        jaw = get_sitstand_spec().body("jaw_soft")
        self.assertAlmostEqual(jaw.mass, 0.16897934171250231, places=9)
        self.assertAlmostEqual(jaw.ipos[1], 0.003631126265532206, places=9)


class ComOffsetRangeTest(unittest.TestCase):
    def test_parse_mm_to_m_and_zero_disables(self):
        import mjlab  # noqa: F401
        from mjlab_microduck.tasks import single_leg_mdp as mdp
        self.assertAlmostEqual(mdp.parse_com_offset_range("5"), 0.005)
        self.assertAlmostEqual(mdp.parse_com_offset_range("0"), 0.0)
        self.assertAlmostEqual(mdp.parse_com_offset_range("2.5"), 0.0025)
        for bad in ("abc", "-1", "25", ""):
            with self.assertRaises(ValueError):
                mdp.parse_com_offset_range(bad)


class ComOffsetTorqueTest(unittest.TestCase):
    def _env(self, n=2, quat=None):
        import torch
        from types import SimpleNamespace

        class _Data:
            pass

        class _Asset:
            pass

        data = _Data()
        data.root_link_quat_w = (torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n)
                                 if quat is None else quat)
        asset = _Asset()
        asset.data = data
        calls = {}

        def _write(forces=None, torques=None, body_ids=None, env_ids=None):
            calls["forces"] = forces
            calls["torques"] = torques
            calls["body_ids"] = body_ids

        asset.write_external_wrench_to_sim = _write
        env = SimpleNamespace(num_envs=n, device="cpu", scene={"robot": asset})
        return env, calls

    def test_sample_is_bounded(self):
        import mjlab  # noqa: F401
        import torch
        from mjlab_microduck.tasks import single_leg_mdp as mdp
        env, _ = self._env(n=64)
        mdp.sample_com_offset(env, torch.arange(64), max_offset_m=0.005)
        off = env._com_offset_xy
        self.assertEqual(tuple(off.shape), (64, 2))
        self.assertLessEqual(float(off.abs().max()), 0.005 + 1e-9)

    def test_left_offset_gives_leftward_tipping_torque(self):
        import mjlab  # noqa: F401
        import torch
        from types import SimpleNamespace
        from mjlab_microduck.tasks import single_leg_mdp as mdp
        env, calls = self._env(n=1)
        env._com_offset_xy = torch.tensor([[0.0, 0.005]])
        cfg = SimpleNamespace(name="robot", body_ids=[0])
        out = mdp.apply_com_offset_torque(env, asset_cfg=cfg, total_mass_kg=0.8459)
        self.assertTrue(torch.allclose(out, torch.zeros(1)))
        tau = calls["torques"][0, 0]
        self.assertAlmostEqual(float(tau[0]), -0.8459 * 9.81 * 0.005, places=5)
        self.assertAlmostEqual(float(tau[1]), 0.0, places=9)
        self.assertAlmostEqual(float(tau[2]), 0.0, places=9)
        self.assertTrue(torch.allclose(calls["forces"], torch.zeros_like(calls["forces"])))

    def test_no_offset_writes_nothing(self):
        import mjlab  # noqa: F401
        from mjlab_microduck.tasks import single_leg_mdp as mdp
        env, calls = self._env(n=1)
        out = mdp.apply_com_offset_torque(env, asset_cfg=None)
        self.assertEqual(len(calls), 0)
        self.assertEqual(float(out.abs().max()), 0.0)


class HeadSagTest(unittest.TestCase):
    def test_parse_degrees_to_radians_and_zero_disables(self):
        import math
        import mjlab  # noqa: F401
        from mjlab_microduck.tasks import single_leg_mdp as mdp
        yaw, roll = mdp.parse_head_sag_range("17,20")
        self.assertAlmostEqual(yaw, math.radians(17.0))
        self.assertAlmostEqual(roll, math.radians(20.0))
        self.assertEqual(mdp.parse_head_sag_range("0"), (0.0, 0.0))
        self.assertEqual(mdp.parse_head_sag_range("0,0"), (0.0, 0.0))
        for bad in ("abc", "-1,5", "17,40", "17"):
            with self.assertRaises(ValueError):
                mdp.parse_head_sag_range(bad)

    def test_sample_head_sag_is_bounded_and_nonnegative(self):
        import math
        import mjlab  # noqa: F401
        import torch
        from types import SimpleNamespace
        from mjlab_microduck.tasks import single_leg_mdp as mdp
        env = SimpleNamespace(num_envs=64, device="cpu")
        mdp.sample_head_sag(env, torch.arange(64),
                            max_yaw_rad=math.radians(17.0),
                            max_roll_rad=math.radians(20.0))
        sag = env._head_sag_rad
        self.assertEqual(tuple(sag.shape), (64, 2))
        self.assertGreaterEqual(float(sag.min()), 0.0)
        self.assertLessEqual(float(sag[:, 0].max()), math.radians(17.0) + 1e-9)
        self.assertLessEqual(float(sag[:, 1].max()), math.radians(20.0) + 1e-9)

    def test_apply_head_sag_pulls_targets_toward_zero(self):
        import math
        import mjlab  # noqa: F401
        import torch
        from mjlab_microduck.tasks import single_leg_mdp as mdp
        target = torch.zeros((2, 14))
        target[0, 7] = -math.radians(63.9)
        target[0, 8] = -math.radians(25.0)
        target[1, 7] = math.radians(104.8)
        target[1, 8] = -math.radians(25.0)
        sag = torch.tensor([[math.radians(17.0), math.radians(20.0)],
                            [0.0, math.radians(10.0)]])
        out = mdp.apply_head_sag(target, sag)
        self.assertAlmostEqual(float(out[0, 7]), -math.radians(63.9 - 17.0), places=6)
        self.assertAlmostEqual(float(out[0, 8]), -math.radians(25.0 - 20.0), places=6)
        self.assertAlmostEqual(float(out[1, 7]), math.radians(104.8), places=6)
        self.assertAlmostEqual(float(out[1, 8]), -math.radians(25.0 - 10.0), places=6)
        self.assertTrue(torch.equal(out[:, :7], target[:, :7]))
        self.assertTrue(torch.equal(out[:, 9:], target[:, 9:]))


class NewDRCfgTest(unittest.TestCase):
    def _run(self, env_extra, code):
        import json
        import os
        import subprocess
        import sys
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("XGODUCK_COM_OFFSET", "XGODUCK_HEAD_SAG",
                                    "XGODUCK_MOTOR_GAIN"))}
        env.update(env_extra)
        result = subprocess.run([sys.executable, "-c", code], env=env,
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_default_registers_head_sag_and_motor_gain_dr(self):
        code = (
            "import json\n"
            "from mjlab.tasks.registry import load_env_cfg\n"
            "c = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real')\n"
            "print(json.dumps({'head_sag': 'reset_single_leg_head_sag' in c.events,\n"
            "  'gains': 'randomize_motor_gains' in c.events,\n"
            "  'com': 'reset_single_leg_com_offset' in c.events}))\n")
        data = self._run({}, code)
        self.assertTrue(data["head_sag"])
        self.assertTrue(data["gains"])
        self.assertTrue(data["com"])

    def test_zero_disables_the_new_dr(self):
        code = (
            "import json\n"
            "from mjlab.tasks.registry import load_env_cfg\n"
            "c = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real')\n"
            "print(json.dumps({'head_sag': 'reset_single_leg_head_sag' in c.events,\n"
            "  'gains': 'randomize_motor_gains' in c.events,\n"
            "  'com': 'reset_single_leg_com_offset' in c.events}))\n")
        data = self._run({"XGODUCK_HEAD_SAG_DEG": "0",
                          "XGODUCK_MOTOR_GAIN_DR": "0",
                          "XGODUCK_COM_OFFSET_RANGE": "0"}, code)
        self.assertFalse(data["head_sag"])
        self.assertFalse(data["gains"])
        self.assertFalse(data["com"])


class HeadYawLimitTest(unittest.TestCase):
    def test_single_leg_spec_head_yaw_is_limited_to_88_deg(self):
        import math
        import mjlab  # noqa: F401
        from mjlab_microduck.tasks import _single_leg_padded_spec
        rng = list(_single_leg_padded_spec().joint("head_yaw").range)
        self.assertAlmostEqual(rng[0], -math.radians(88.0), places=6)
        self.assertAlmostEqual(rng[1], math.radians(88.0), places=6)

    def test_pose_reward_covers_the_head_joints(self):
        import mjlab  # noqa: F401
        from mjlab_microduck.tasks import single_leg_mdp as mdp
        self.assertEqual(sorted(mdp._POSE_JOINTS), list(range(14)))
        for j in (5, 6, 7, 8):
            self.assertIn(j, mdp._POSE_JOINTS)


class HeadPoseRewardTest(unittest.TestCase):
    def test_head_pose_reward_is_registered_with_weight(self):
        import mjlab  # noqa: F401
        from mjlab.tasks.registry import load_env_cfg
        from mjlab_microduck.tasks import single_leg_mdp as mdp
        self.assertEqual(mdp._HEAD_JOINTS, [5, 6, 7, 8])
        c = load_env_cfg("Mjlab-SingleLeg-Flat-XgoDuck-Real")
        term = c.rewards["single_leg_head_pose"]
        self.assertAlmostEqual(term.weight, 2.0)
        self.assertIn("left_overrides", term.params)
        self.assertIn("right_overrides", term.params)
        l1 = c.rewards["single_leg_head_pose_l1"]
        self.assertAlmostEqual(l1.weight, 2.0)
        self.assertTrue(callable(mdp.single_leg_head_pose_l1))


if __name__ == "__main__":
    unittest.main()
