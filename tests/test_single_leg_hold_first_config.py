import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from mjlab_microduck.tasks import microduck_single_leg_env_cfg as cfgmod


class HoldFirstConfigTest(unittest.TestCase):
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('XGODUCK_REFERENCE_RESET_FRACTION', None)
            os.environ.pop('XGODUCK_ASSIST_FADE', None)
            self.assertEqual(cfgmod._reference_reset_fraction(), 0.4)
            self.assertEqual(cfgmod._assist_fade_iters(), 4000)

    def test_hold_first_values(self):
        with patch.dict(os.environ, {'XGODUCK_REFERENCE_RESET_FRACTION': '1.0',
                                     'XGODUCK_ASSIST_FADE': '1000'}):
            self.assertEqual(cfgmod._reference_reset_fraction(), 1.0)
            self.assertEqual(cfgmod._assist_fade_iters(), 1000)

    def test_invalid_values_raise(self):
        with patch.dict(os.environ, {'XGODUCK_REFERENCE_RESET_FRACTION': '1.5'}):
            with self.assertRaises(ValueError):
                cfgmod._reference_reset_fraction()
        with patch.dict(os.environ, {'XGODUCK_ASSIST_FADE': '0'}):
            with self.assertRaises(ValueError):
                cfgmod._assist_fade_iters()

    def test_real_cfg_uses_the_hold_first_values(self):
        env = {**os.environ,
               'XGODUCK_REFERENCE_RESET_FRACTION': '1.0',
               'XGODUCK_ASSIST_FADE': '1000'}
        code = (
            "import json\n"
            "from mjlab.tasks.registry import load_env_cfg\n"
            "c = load_env_cfg('Mjlab-SingleLeg-Flat-XgoDuck-Real', play=False)\n"
            "print(json.dumps({\n"
            "  'fraction': c.events['reset_single_leg_stance'].params['fraction'],\n"
            "  'assist': c.curriculum['single_leg_assist'].params['stages'],\n"
            "}))\n")
        result = subprocess.run([sys.executable, '-c', code], env=env,
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        data = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(data['fraction'], 1.0)
        self.assertEqual(data['assist'][0]['scale'], 1.0)
        self.assertEqual(data['assist'][-1]['step'], 1000 * 24)


if __name__ == '__main__':
    unittest.main()
