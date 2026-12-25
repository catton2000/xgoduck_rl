"""Rebuild the single-leg reference JSON from the seeded measurement artifact.

The artifact is produced by ``scripts/dump_single_leg_pose.py --seed 42`` on
the balance task (capture obs off, assist off, reference reset off) with
model_500 over 256 envs. The right pose is taken from the artifact's
``joints_rad`` (14 active policy joints) and root fields; the left pose is the
full mirror (legs swap+negate; neck/head pitch copied, head yaw/roll negated;
root roll/y mirrored, pitch/x copied).

Usage:
    python scripts/update_single_leg_reference.py            # rewrite
    python scripts/update_single_leg_reference.py --check    # verify only
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "src" / "mjlab_microduck" / "tasks"
HELPERS_PATH = TASKS_DIR / "single_leg_helpers.py"
DEFAULT_REFERENCE = TASKS_DIR / "single_leg_reference.json"
DEFAULT_ARTIFACT = REPO_ROOT / "tests" / "fixtures" / "single_leg_root_measure.json"

POLICY_JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee",
    "left_ankle", "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee",
    "right_ankle",
)


def _load_helpers():
    spec = importlib.util.spec_from_file_location(
        "single_leg_helpers_update", HELPERS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {HELPERS_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_reference(data: dict, helpers, artifact: dict) -> dict:
    joints = {
        str(i): float(artifact["joints_rad"][name])
        for i, name in enumerate(POLICY_JOINTS)
    }
    # On a flat floor root x/y/yaw are GLOBAL PLACEMENT, not stance
    # parameters: the robot can stand at any x/y/yaw with the same joints,
    # roll/pitch and z. The artifact's root_rel x/y/yaw drift is measurement
    # metadata only and is intentionally NOT applied (0 here).
    right = {
        "joint_overrides": joints,
        "root_roll_deg": float(artifact["root_roll_deg"]),
        "root_pitch_deg": float(artifact["root_pitch_deg"]),
        "trunk_x_mm": 0.0,
        "trunk_shift_mm": 0.0,
        "trunk_z": float(artifact["root_pos_mm"][2]) / 1000.0,
    }
    left = helpers.mirror_reference(right)

    updated = dict(data)
    updated["right"] = right
    updated["left"] = left
    updated["source"] = (
        "Measured 2026-12-23 from model_500 on the balance task "
        f"(capture obs off, assist off, reference reset off), seed "
        f"{artifact['seed']}, {artifact['num_envs']} envs, "
        f"{artifact['valid_envs']} valid; stable stance parameters: trunk z "
        f"{right['trunk_z'] * 1000:.1f} mm, roll {right['root_roll_deg']} deg, "
        f"pitch {right['root_pitch_deg']} deg, plus the artifact joints. The "
        f"artifact's root_rel x/y ({artifact['root_rel_mm'][0]}/"
        f"{artifact['root_rel_mm'][1]} mm) and yaw are GLOBAL PLACEMENT "
        "metadata on a flat floor and are intentionally not applied "
        "(reference x/y = 0). Left is the full mirror (roll mirrored, pitch "
        "copied); the support footprint is world-axis aligned.")
    updated["why"] = (
        "The static solver keyframe failed its own PD validation; this is the "
        "pose the good 2026-12-17 policy actually held under the reference "
        "measurement. Left is generated as the full mirror of the measured "
        "right pose so the two sides cannot drift apart.")
    return updated


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", default=str(DEFAULT_REFERENCE))
    ap.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    helpers = _load_helpers()
    path = Path(args.path)
    data = json.loads(path.read_text(encoding="utf-8"))
    artifact = json.loads(Path(args.artifact).read_text(encoding="utf-8"))
    updated = build_reference(data, helpers, artifact)

    if args.check:
        same = (json.dumps(data, sort_keys=True)
                == json.dumps(updated, sort_keys=True))
        print("reference is up to date" if same else "reference NEEDS update")
        return 0 if same else 1

    path.write_text(json.dumps(updated, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path} from {args.artifact}")
    print("right root:", {k: updated["right"][k] for k in
                          ("root_roll_deg", "root_pitch_deg", "trunk_x_mm",
                           "trunk_shift_mm", "trunk_z")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
