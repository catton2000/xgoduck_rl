import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'eval_clean_stance', ROOT / 'scripts/eval_clean_stance.py')
eval_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_mod)

XGODUCK = ROOT / 'src/mjlab_microduck/tasks/single_leg_reference_xgoduck.json'
DEFAULT = ROOT / 'src/mjlab_microduck/tasks/single_leg_reference.json'


class TargetHeightsTest(unittest.TestCase):
    def test_xgoduck_reference_heights(self):
        keyframes = json.loads(XGODUCK.read_text(encoding='utf-8'))
        left, right = eval_mod.target_heights(keyframes, 1.0)
        self.assertAlmostEqual(right, 0.151068, places=6)
        self.assertAlmostEqual(left, 0.152463, places=6)

    def test_default_tilt_gate_allows_the_real_pose(self):
        # The real natural-envelope pose leans ~28.6 deg, so the old 25 deg
        # gate would mark the reference pose itself as a tilt violation.
        self.assertEqual(eval_mod.TILT_MAX_DEG, 42.0)
        args = eval_mod.build_parser().parse_args(["--checkpoint", "x.pt"])
        self.assertEqual(args.tilt_max, 42.0)

    def test_lift_scale_blends_from_stand(self):
        keyframes = json.loads(XGODUCK.read_text(encoding='utf-8'))
        left, right = eval_mod.target_heights(keyframes, 0.0)
        self.assertAlmostEqual(left, keyframes['stand_z'], places=6)
        self.assertAlmostEqual(right, keyframes['stand_z'], places=6)

    def test_default_reference_heights_are_unchanged(self):
        keyframes = json.loads(DEFAULT.read_text(encoding='utf-8'))
        left, right = eval_mod.target_heights(keyframes, 1.0)
        self.assertAlmostEqual(right, 0.1368, places=4)


class ReferenceResolutionTest(unittest.TestCase):
    def _cfg(self, reset=None, hold=None):
        from types import SimpleNamespace
        events = {}
        rewards = {}
        if reset is not None:
            events['reset_single_leg_stance'] = SimpleNamespace(
                params={'reference_path': reset})
        if hold is not None:
            rewards['single_leg_hold'] = SimpleNamespace(
                params={'reference_path': hold})
        return SimpleNamespace(events=events, rewards=rewards)

    def test_cli_reference_wins(self):
        cfg = self._cfg(reset='a.json', hold='b.json')
        self.assertEqual(
            eval_mod.resolve_reference_path('cli.json', cfg, 'def.json'),
            'cli.json')

    def test_falls_back_to_the_hold_reward_when_reset_event_is_missing(self):
        # XGODUCK_REFERENCE_RESET=0 drops the reset event; the hold reward's
        # reference must still drive the metric, not the old microduck default.
        cfg = self._cfg(hold='hold.json')
        self.assertEqual(
            eval_mod.resolve_reference_path(None, cfg, 'def.json'),
            'hold.json')

    def test_falls_back_to_the_default_when_nothing_declares_a_reference(self):
        cfg = self._cfg()
        self.assertEqual(
            eval_mod.resolve_reference_path(None, cfg, 'def.json'),
            'def.json')

    def test_cli_reference_overrides_reset_and_hold(self):
        cfg = self._cfg(reset='old.json', hold='old.json')
        eval_mod.apply_reference_override(cfg, 'new.json')
        self.assertEqual(
            cfg.events['reset_single_leg_stance'].params['reference_path'],
            'new.json')
        self.assertEqual(
            cfg.rewards['single_leg_hold'].params['reference_path'],
            'new.json')


if __name__ == '__main__':
    unittest.main()
