# -*- coding: utf-8 -*-
"""CPU tests for the mirrored single-leg reference and reset root state.

Loads ``single_leg_helpers.py`` by file path (the package ``__init__`` imports
mjlab, which the workstation lacks) and checks the reference JSON on disk.

Run from the repo root:
    python -m unittest tests.test_single_leg_reference_reset -v
"""

import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HELPERS_PATH = (
    REPO_ROOT / "src" / "mjlab_microduck" / "tasks" / "single_leg_helpers.py")
REFERENCE_PATH = (
    REPO_ROOT / "src" / "mjlab_microduck" / "tasks" / "single_leg_reference.json")
ARTIFACT_PATH = REPO_ROOT / "tests" / "fixtures" / "single_leg_root_measure.json"

LEG_LEFT = (0, 1, 2, 3, 4)
LEG_RIGHT = (9, 10, 11, 12, 13)
POLICY_JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee",
    "left_ankle", "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee",
    "right_ankle",
)


def load_helpers():
    name = "single_leg_helpers_under_test"
    spec = importlib.util.spec_from_file_location(name, HELPERS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {HELPERS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_reference():
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


def load_artifact():
    return json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))


def independent_mirror(artifact):
    """Left pose/root computed straight from the artifact, not the helper."""
    joints = {i: float(artifact["joints_rad"][name])
              for i, name in enumerate(POLICY_JOINTS)}
    mirrored = {}
    for i in LEG_LEFT:
        mirrored[i] = -joints[9 + i]
    for i in LEG_RIGHT:
        mirrored[i] = -joints[i - 9]
    mirrored[5] = joints[5]
    mirrored[6] = joints[6]
    mirrored[7] = -joints[7]
    mirrored[8] = -joints[8]
    root = {
        "roll": -float(artifact["root_roll_deg"]),
        "pitch": float(artifact["root_pitch_deg"]),
        "x": float(artifact["root_rel_mm"][0]),
        "y": -float(artifact["root_rel_mm"][1]),
        "z": float(artifact["root_pos_mm"][2]) / 1000.0,
    }
    return mirrored, root


class MirrorReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = load_helpers()

    def test_mirror_swaps_and_negates_legs(self):
        right = {"joint_overrides": {str(i): 0.1 * (i + 1) for i in range(14)}}
        mirrored = self.helpers.mirror_reference(right)
        overrides = {int(k): float(v) for k, v in
                     mirrored["joint_overrides"].items()}
        for i in LEG_LEFT:
            self.assertAlmostEqual(overrides[i], -right["joint_overrides"][str(9 + i)])
        for i in LEG_RIGHT:
            self.assertAlmostEqual(overrides[i], -right["joint_overrides"][str(i - 9)])

    def test_mirror_head_rule(self):
        right = {"joint_overrides": {str(i): 0.1 * (i + 1) for i in range(14)}}
        mirrored = self.helpers.mirror_reference(right)
        overrides = {int(k): float(v) for k, v in
                     mirrored["joint_overrides"].items()}
        # neck_pitch and head_pitch copied; head_yaw/head_roll negated.
        self.assertAlmostEqual(overrides[5], right["joint_overrides"]["5"])
        self.assertAlmostEqual(overrides[6], right["joint_overrides"]["6"])
        self.assertAlmostEqual(overrides[7], -right["joint_overrides"]["7"])
        self.assertAlmostEqual(overrides[8], -right["joint_overrides"]["8"])

    def test_mirror_root_fields(self):
        right = {"joint_overrides": {}, "root_roll_deg": 21.2,
                 "root_pitch_deg": -3.2, "trunk_x_mm": 17.6,
                 "trunk_shift_mm": -2.7, "trunk_z": 0.1366}
        mirrored = self.helpers.mirror_reference(right)
        # roll and lateral shift mirror; pitch and fore-aft x do not.
        self.assertAlmostEqual(mirrored["root_roll_deg"], -21.2)
        self.assertAlmostEqual(mirrored["root_pitch_deg"], -3.2)
        self.assertAlmostEqual(mirrored["trunk_x_mm"], 17.6)
        self.assertAlmostEqual(mirrored["trunk_shift_mm"], 2.7)
        self.assertAlmostEqual(mirrored["trunk_z"], 0.1366)

    def test_json_left_is_the_mirror_of_right(self):
        data = load_reference()
        expected = self.helpers.mirror_reference(data["right"])
        self.assertEqual(
            {int(k): float(v) for k, v in
             expected["joint_overrides"].items()},
            {int(k): float(v) for k, v in
             data["left"]["joint_overrides"].items()})
        self.assertAlmostEqual(data["right"]["root_roll_deg"], 21.8)
        self.assertAlmostEqual(data["left"]["root_roll_deg"], -21.8)
        self.assertAlmostEqual(data["right"]["root_pitch_deg"], -3.0)
        self.assertAlmostEqual(data["left"]["root_pitch_deg"], -3.0)
        self.assertAlmostEqual(data["right"]["trunk_x_mm"], 0.0)
        self.assertAlmostEqual(data["left"]["trunk_x_mm"], 0.0)
        self.assertAlmostEqual(data["right"]["trunk_shift_mm"], 0.0)
        self.assertAlmostEqual(data["left"]["trunk_shift_mm"], 0.0)
        self.assertAlmostEqual(data["right"]["trunk_z"], 0.1368)
        self.assertAlmostEqual(data["left"]["trunk_z"], 0.1368)
        right_deg = {int(k): math.degrees(float(v)) for k, v in
                     data["right"]["joint_overrides"].items()}
        self.assertAlmostEqual(right_deg[0], -12.5, places=1)   # left yaw
        self.assertAlmostEqual(right_deg[2], 44.1, places=1)    # swing pitch
        self.assertAlmostEqual(right_deg[7], -44.8, places=1)   # head yaw
        self.assertAlmostEqual(right_deg[9], 13.2, places=1)    # support yaw
        self.assertAlmostEqual(right_deg[12], 13.8, places=1)   # support knee


class ArtifactSourceTest(unittest.TestCase):
    """The reference JSON must be reproducible from the checked-in artifact."""

    @classmethod
    def setUpClass(cls):
        cls.data = load_reference()
        cls.artifact = load_artifact()

    def test_artifact_provenance(self):
        self.assertEqual(self.artifact["seed"], 42)
        self.assertEqual(self.artifact["num_envs"], 256)
        self.assertGreater(self.artifact["valid_envs"], 0)

    def test_right_joints_and_root_match_artifact(self):
        for i, name in enumerate(POLICY_JOINTS):
            self.assertAlmostEqual(
                float(self.data["right"]["joint_overrides"][str(i)]),
                float(self.artifact["joints_rad"][name]), places=6,
                msg=f"right joint {i} ({name})")
        self.assertAlmostEqual(self.data["right"]["root_roll_deg"],
                               self.artifact["root_roll_deg"], places=6)
        self.assertAlmostEqual(self.data["right"]["root_pitch_deg"],
                               self.artifact["root_pitch_deg"], places=6)
        # Root x/y/yaw are global placement on a flat floor, not targets.
        self.assertAlmostEqual(self.data["right"]["trunk_x_mm"], 0.0)
        self.assertAlmostEqual(self.data["right"]["trunk_shift_mm"], 0.0)
        self.assertAlmostEqual(
            self.data["right"]["trunk_z"],
            float(self.artifact["root_pos_mm"][2]) / 1000.0, places=6)

    def test_left_is_an_independent_mirror_of_the_artifact(self):
        joints, root = independent_mirror(self.artifact)
        for i in range(14):
            self.assertAlmostEqual(
                float(self.data["left"]["joint_overrides"][str(i)]),
                joints[i], places=6, msg=f"left joint {i}")
        self.assertAlmostEqual(self.data["left"]["root_roll_deg"],
                               root["roll"], places=6)
        self.assertAlmostEqual(self.data["left"]["root_pitch_deg"],
                               root["pitch"], places=6)
        self.assertAlmostEqual(self.data["left"]["trunk_x_mm"], 0.0)
        self.assertAlmostEqual(self.data["left"]["trunk_shift_mm"], 0.0)
        self.assertAlmostEqual(self.data["left"]["trunk_z"],
                               root["z"], places=6)


class ReferenceSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = load_helpers()
        cls.data = load_reference()

    def test_right_command_selects_right_pose_and_positive_roll(self):
        root = self.helpers.reference_root(self.data, True)
        self.assertEqual(root["side"], "right")
        self.assertAlmostEqual(root["roll_deg"], 21.8)
        self.assertAlmostEqual(root["pitch_deg"], -3.0)
        self.assertAlmostEqual(root["trunk_x_mm"], 0.0)
        self.assertAlmostEqual(root["trunk_shift_mm"], 0.0)
        self.assertAlmostEqual(root["trunk_z"], 0.1368)

    def test_left_command_selects_left_pose_and_negative_roll(self):
        root = self.helpers.reference_root(self.data, False)
        self.assertEqual(root["side"], "left")
        self.assertAlmostEqual(root["roll_deg"], -21.8)
        self.assertAlmostEqual(root["pitch_deg"], -3.0)
        self.assertAlmostEqual(root["trunk_x_mm"], 0.0)
        self.assertAlmostEqual(root["trunk_shift_mm"], 0.0)
        self.assertAlmostEqual(root["trunk_z"], 0.1368)

    def test_reset_root_offsets_selects_the_command_side(self):
        right = self.helpers.reset_root_offsets(self.data, True)
        left = self.helpers.reset_root_offsets(self.data, False)
        self.assertAlmostEqual(right["x_m"], 0.0)
        self.assertAlmostEqual(right["y_m"], 0.0)
        self.assertAlmostEqual(right["z_m"], 0.1368)
        self.assertAlmostEqual(right["roll_deg"], 21.8)
        self.assertAlmostEqual(right["pitch_deg"], -3.0)
        self.assertAlmostEqual(left["x_m"], 0.0)
        self.assertAlmostEqual(left["y_m"], 0.0)
        self.assertAlmostEqual(left["roll_deg"], -21.8)
        self.assertAlmostEqual(left["pitch_deg"], -3.0)

    def test_missing_root_fields_fall_back_to_measured_values(self):
        data = {"left": {"joint_overrides": {}, "trunk_z": 0.137},
                "right": {"joint_overrides": {}, "trunk_z": 0.137}}
        self.assertAlmostEqual(
            self.helpers.reference_root(data, True)["roll_deg"], 21.8)
        self.assertAlmostEqual(
            self.helpers.reference_root(data, False)["roll_deg"], -21.8)
        self.assertAlmostEqual(
            self.helpers.reference_root(data, True)["pitch_deg"], -3.0)


class QuaternionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = load_helpers()

    def test_identity(self):
        self.assertEqual(self.helpers.quat_from_euler(0.0), (1.0, 0.0, 0.0, 0.0))

    def test_roll_about_forward_axis(self):
        half = math.radians(22.1) / 2.0
        quat = self.helpers.quat_from_euler(22.1)
        self.assertAlmostEqual(quat[0], math.cos(half), places=9)
        self.assertAlmostEqual(quat[1], math.sin(half), places=9)
        self.assertAlmostEqual(quat[2], 0.0, places=9)
        self.assertAlmostEqual(quat[3], 0.0, places=9)

    def test_yaw_about_vertical_axis(self):
        half = math.radians(10.0) / 2.0
        quat = self.helpers.quat_from_euler(0.0, 0.0, 10.0)
        self.assertAlmostEqual(quat[0], math.cos(half), places=9)
        self.assertAlmostEqual(quat[3], math.sin(half), places=9)

    def test_pitch_about_lateral_axis(self):
        half = math.radians(-3.2) / 2.0
        quat = self.helpers.quat_from_euler(0.0, -3.2)
        self.assertAlmostEqual(quat[0], math.cos(half), places=9)
        self.assertAlmostEqual(quat[2], math.sin(half), places=9)


if __name__ == "__main__":
    unittest.main()
