import tempfile
from pathlib import Path
import unittest

from mjlab_microduck.tasks import single_leg_helpers as sl

FIXTURE = Path(__file__).with_name('fixtures') / 'single_leg_keyframes.json'


class HelperTest(unittest.TestCase):
    def test_encode_command_left_lift(self):
        self.assertEqual(sl.encode_command(True, 0), (1.0, 0.0, 0.0))

    def test_encode_command_right_stand(self):
        self.assertEqual(sl.encode_command(False, 1), (0.0, 1.0, 0.0))

    def test_encode_command_rejects_bad_side(self):
        with self.assertRaises(ValueError):
            sl.encode_command(True, 2)

    def test_select_left_right(self):
        k = {'left': {'x': 1}, 'right': {'x': 2}, 'stand': {'x': 0}}
        self.assertEqual(sl.select_keyframe(k, 1.0, 0.0)['x'], 1)
        self.assertEqual(sl.select_keyframe(k, 1.0, 1.0)['x'], 2)

    def test_select_stand_when_lift_low(self):
        k = {'stand': {'x': 0}, 'left': {'x': 1}, 'right': {'x': 2}}
        self.assertEqual(sl.select_keyframe(k, 0.0, 1.0)['x'], 0)

    def test_load_fixture(self):
        k = sl.load_keyframes(FIXTURE)
        self.assertEqual(k['stand_z'], 0.139158)
        self.assertIn('left', k)

    def test_load_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            sl.load_keyframes('/nonexistent/single_leg.json')

    def test_load_rejects_bad_json(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'bad.json'
            p.write_text('{not json', encoding='utf-8')
            with self.assertRaises(ValueError):
                sl.load_keyframes(p)


if __name__ == '__main__':
    unittest.main()
