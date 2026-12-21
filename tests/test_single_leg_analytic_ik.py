# -*- coding: utf-8 -*-
"""Regression tests for the analytic leg IK, runnable without MuJoCo or mjlab.

The module under test is loaded straight from its file path so that importing
``mjlab_microduck.tasks`` (whose ``__init__`` imports ``mjlab``) is bypassed.
Geometry constants and reference solutions come from the committed fixture
``tests/fixtures/single_leg_analytic_ik.json``:

* chain data was produced by ``LegChain.to_data()`` (plain JSON), and
* reference solutions were produced by the original MuJoCo ``duck_sim.ik.LegIK``
  in the sim sandbox.

One test spawns a subprocess whose import machinery raises ``ImportError`` for
``mujoco``/``mjlab`` to prove the serialized-data path works on a board that
has neither. The others re-check all four alignment cases and the seed clip.

Run:
    python -m unittest tests.test_single_leg_analytic_ik -v
"""

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    REPO_ROOT / "src" / "mjlab_microduck" / "tasks" / "single_leg_analytic_ik.py"
)
FIXTURE_PATH = Path(__file__).with_name("fixtures") / "single_leg_analytic_ik.json"
LEGS = ("L", "R")


def load_module():
    """Load the module from its file, bypassing the mjlab-importing package."""
    name = "single_leg_analytic_ik_under_test"
    spec = importlib.util.spec_from_file_location(name, MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    # Register before exec: dataclasses resolves annotations via sys.modules.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_fixture():
    with FIXTURE_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# Import-time guard: an executor on a machine without MuJoCo must still rule
# out that simply importing the module tried to pull either dependency in.
_BLOCKED_IMPORT_SCRIPT = r"""
import importlib.util
import json
import sys
from pathlib import Path

BLOCKED = {"mujoco", "mjlab"}


class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked by blocked-import test: {fullname}")
        return None


sys.meta_path.insert(0, Blocker())

module_path = Path(sys.argv[1])
fixture_path = Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("single_leg_analytic_ik_blocked", module_path)
if spec is None or spec.loader is None:
    raise SystemExit(f"cannot load {module_path}")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

# The blocker must actually be in force, and the import must not have cached
# either dependency behind our back.
for name in sorted(BLOCKED):
    try:
        __import__(name)
    except ImportError:
        pass
    else:
        raise SystemExit(f"blocker failed: {name} imported")
    if name in sys.modules:
        raise SystemExit(f"blocker failed: {name} in sys.modules")

data = json.loads(fixture_path.read_text(encoding="utf-8"))
chains = {leg: module.leg_chain_from_data(d) for leg, d in data["chains"].items()}

stand = data["stand"]
case = data["cases"][0]  # standing pose
tol = data["tolerance"]
for leg in ("L", "R"):
    q14, _ = module.solve_leg(
        leg, stand["root_xyz"], case["targets"][leg], stand["q14"],
        data["pitch_ref"][leg], chain=chains[leg],
    )
    ref = case["reference"][leg]
    slots = data["joint_slots"][leg]
    joint_err = max(abs(q14[s] - ref["q14"][s]) for s in slots)
    foot = chains[leg].foot_position(stand["root_xyz"], q14)
    foot_err = sum((foot[i] - ref["foot_xyz"][i]) ** 2 for i in range(3)) ** 0.5
    if not foot_err < tol["foot_m"]:
        raise SystemExit(f"{leg}: foot error {foot_err:.3e} >= {tol['foot_m']}")
    if not joint_err < tol["joint_rad"]:
        raise SystemExit(f"{leg}: joint error {joint_err:.3e} >= {tol['joint_rad']}")
    print(f"{leg}: foot_err={foot_err:.3e} m joint_err={joint_err:.3e} rad")

print("BLOCKED_IMPORT_OK")
"""


class AnalyticIkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()
        cls.fixture = load_fixture()
        cls.chains = {
            leg: cls.module.leg_chain_from_data(data)
            for leg, data in cls.fixture["chains"].items()
        }
        cls.stand = cls.fixture["stand"]
        cls.tol = cls.fixture["tolerance"]

    def test_serialized_chain_roundtrip(self):
        """to_data() output is JSON and rebuilds an equivalent chain."""
        for leg, data in self.fixture["chains"].items():
            rebuilt = self.module.leg_chain_from_data(data)
            self.assertEqual(rebuilt.leg, leg)
            self.assertEqual(rebuilt.solved_q14, self.chains[leg].solved_q14)
            self.assertEqual(
                [link.name for link in rebuilt.solved_links],
                [link.name for link in self.chains[leg].solved_links],
            )
            # Exactly JSON types: no NumPy arrays leaked into the dict.
            json.dumps(data)
            for link in data["links"]:
                self.assertIsInstance(link["q14_index"], int)
                self.assertIsInstance(link["pos"], list)

    def test_alignment_all_cases_both_legs(self):
        """Serialized chains reproduce LegIK within the fixed tolerances."""
        q_stand = self.stand["q14"]
        for case in self.fixture["cases"]:
            root = case["root_xyz"]
            for leg in LEGS:
                chain = self.chains[leg]
                q14, _ = self.module.solve_leg(
                    leg, root, case["targets"][leg], q_stand,
                    self.fixture["pitch_ref"][leg], chain=chain,
                )
                ref = case["reference"][leg]
                slots = self.fixture["joint_slots"][leg]
                joint_err = max(abs(q14[s] - ref["q14"][s]) for s in slots)
                foot = chain.foot_position(root, q14)
                foot_err = float(np.linalg.norm(
                    np.asarray(foot) - np.asarray(ref["foot_xyz"], dtype=float)))
                msg = (f"case {case['name']!r} leg {leg}: "
                       f"foot {foot_err:.3e} m, joint {joint_err:.3e} rad")
                self.assertLess(foot_err, self.tol["foot_m"], msg)
                self.assertLess(joint_err, self.tol["joint_rad"], msg)

    def test_out_of_limit_seed_is_clipped_before_first_residual(self):
        """A wild seed must be clamped, not evaluated unchanged."""
        chain = self.chains["L"]
        q_stand = list(self.stand["q14"])
        slots = list(chain.solved_q14)
        lo = [link.lo for link in chain.solved_links]
        hi = [link.hi for link in chain.solved_links]

        seed = list(q_stand)
        seed[slots[0]] = hi[0] + 1.0
        seed[slots[1]] = lo[1] - 1.0

        # rounds=0 / iters=0 returns the (clipped) starting point untouched.
        q, _ = chain.solve(
            self.stand["root_xyz"], list(self.stand["root_xyz"]), q_stand,
            self.fixture["pitch_ref"]["L"], seed=seed, rounds=0, iters=0,
        )
        expected = np.array(seed, dtype=float)
        expected[slots] = np.clip(expected[slots], lo, hi)
        self.assertTrue(np.allclose(q, expected))
        self.assertGreaterEqual(q[slots[0]], hi[0] - 1e-12)
        self.assertLessEqual(q[slots[1]], lo[1] + 1e-12)

    def test_solve_leg_rejects_mismatched_chain(self):
        with self.assertRaises(ValueError):
            self.module.solve_leg(
                "R", self.stand["root_xyz"], self.stand["root_xyz"],
                self.stand["q14"], self.fixture["pitch_ref"]["R"],
                chain=self.chains["L"],
            )

    def test_blocked_import_subprocess_standing_pose(self):
        """Import and solve with mujoco/mjlab blocked at the import machinery."""
        proc = subprocess.run(
            [sys.executable, "-c", _BLOCKED_IMPORT_SCRIPT,
             str(MODULE_PATH), str(FIXTURE_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            proc.returncode, 0,
            msg=f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        self.assertIn("BLOCKED_IMPORT_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
