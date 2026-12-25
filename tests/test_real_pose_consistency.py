import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'check_real_pose_consistency',
    ROOT / 'scripts/check_real_pose_consistency.py')
chk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chk)

FIXED = ROOT.parent / 'xgoduck-sim/out/xgoduck_swing_envelope_fixed.json'
REF = chk.DEFAULT_REFERENCE


def _fake_cfg(deadband=0.004, ref_path=str(REF), assist=True,
              height_deficit=True, capture_obs=True, clip=None):
    rewards = {
        'capture_margin': SimpleNamespace(params={'deadband_m': deadband}),
        'single_leg_hold': SimpleNamespace(
            params={'reference_path': ref_path}),
    }
    if height_deficit:
        rewards['single_leg_height_deficit'] = SimpleNamespace(params={})
    events = {
        'reset_single_leg_stance': SimpleNamespace(
            params={'reference_path': ref_path}),
    }
    curriculum = {}
    if assist:
        events['single_leg_assist'] = SimpleNamespace(params={})
        curriculum['single_leg_assist'] = object()
    terms = {'capture_point': object()} if capture_obs else {}
    return SimpleNamespace(
        rewards=rewards,
        events=events,
        curriculum=curriculum,
        observations={'actor': SimpleNamespace(terms=terms)},
        actions={'joint_pos': SimpleNamespace(clip=clip)},
    )


class RealPoseConsistencyTest(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(REF.read_text(encoding='utf-8'))

    def test_check_consistency_is_clean(self):
        self.assertEqual(chk.check_consistency(), [])

    def test_reference_mismatch_is_reported(self):
        fixed = json.loads(FIXED.read_text(encoding='utf-8'))
        fixed['right']['tidy']['joints_deg'][0] += 1.0
        problems = chk.check_reference(fixed, self.reference)
        self.assertTrue(any('right' in p and 'joint 0' in p for p in problems))

    def test_margin_not_above_deadband_is_reported(self):
        fixed = json.loads(FIXED.read_text(encoding='utf-8'))
        fixed['right']['tidy']['margin_mm'] = 3.0
        problems = chk.check_reference(fixed, self.reference)
        self.assertTrue(any('margin' in p and 'deadband' in p
                            for p in problems))

    def test_s1_command_requires_reset_pin_and_keeps_assist(self):
        self.assertEqual(chk.check_s1_command(chk.S1_COMMAND), [])
        bad = chk.S1_COMMAND.replace(
            'XGODUCK_REFERENCE_RESET_FRACTION=1.0',
            'XGODUCK_REFERENCE_RESET_FRACTION=0.4')
        self.assertTrue(chk.check_s1_command(bad))
        bad2 = chk.S1_COMMAND + ' XGODUCK_ASSIST=0'
        self.assertTrue(chk.check_s1_command(bad2))
        bad3 = chk.S1_COMMAND.replace('XGODUCK_ASSIST=1', 'XGODUCK_ASSIST=0')
        self.assertTrue(chk.check_s1_command(bad3))

    def test_s1_command_rejects_near_miss_values(self):
        # Substring matching used to accept these (2000 inside 20000, ...).
        for old, new in (
            ('--agent.max-iterations 2000', '--agent.max-iterations 20000'),
            ('XGODUCK_ASSIST_FADE=1000', 'XGODUCK_ASSIST_FADE=10000'),
            ('XGODUCK_REFERENCE_RESET_FRACTION=1.0',
             'XGODUCK_REFERENCE_RESET_FRACTION=1.05'),
            ('XGODUCK_LIFT_SCALE_FIXED=1.0',
             'XGODUCK_LIFT_SCALE_FIXED=1.05'),
        ):
            bad = chk.S1_COMMAND.replace(old, new)
            self.assertTrue(chk.check_s1_command(bad), msg=f'{old} -> {new}')

    def test_cfg_checks_flag_deadband_assist_and_observations(self):
        ref = self.reference
        hold_z = lambda path: (ref['left']['trunk_z'], ref['right']['trunk_z'])
        self.assertEqual(
            chk.check_cfg(_fake_cfg(), REF, ref, hold_z_targets=hold_z), [])
        bad_deadband = chk.check_cfg(
            _fake_cfg(deadband=0.008), REF, ref, hold_z_targets=hold_z)
        self.assertTrue(any('deadband' in p for p in bad_deadband))
        no_assist = chk.check_cfg(
            _fake_cfg(assist=False), REF, ref, hold_z_targets=hold_z)
        self.assertTrue(any('single_leg_assist' in p for p in no_assist))
        no_deficit = chk.check_cfg(
            _fake_cfg(height_deficit=False), REF, ref, hold_z_targets=hold_z)
        self.assertTrue(any('height_deficit' in p for p in no_deficit))
        no_obs = chk.check_cfg(
            _fake_cfg(capture_obs=False), REF, ref, hold_z_targets=hold_z)
        self.assertTrue(any('capture_point' in p for p in no_obs))

    def test_eval_with_old_tilt_and_heights_is_reported(self):
        fake_eval = SimpleNamespace(
            TILT_MAX_DEG=25.0,
            build_parser=lambda: SimpleNamespace(
                parse_args=lambda argv: SimpleNamespace(tilt_max=25.0)),
            target_heights=lambda kf, scale: (0.15558, 0.15556),
        )
        problems = chk.check_eval(self.reference, eval_mod=fake_eval)
        self.assertTrue(any('TILT_MAX_DEG' in p for p in problems))
        self.assertTrue(any('target height right' in p for p in problems))
        self.assertTrue(any('target height left' in p for p in problems))

    def test_stale_token_in_task_file_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fake.py'
            path.write_text('# 0.15556\n', encoding='utf-8')
            problems = chk.check_stale_tokens([('fake', path)])
            self.assertTrue(any('0.15556' in p for p in problems))


if __name__ == '__main__':
    unittest.main()
