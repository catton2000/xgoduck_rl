#!/usr/bin/env python3
"""Pre-training consistency gate for the real-pose single-leg run.

Checks that the xgoduck reference JSON, the Real task config, the clean-stance
evaluator and the S1 command all agree with the forward solve with head_yaw
limited to +-88 deg and the right reference head_yaw fixed at +88 deg
(``xgoduck-sim/out/xgoduck_swing_envelope_head88_both.json``, 2026-12-28).
``check_consistency`` returns a list of problems; an empty list means consistent.

Run from the xgoduck_rl repo root with the project venv:

    python scripts/check_real_pose_consistency.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import shlex
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = (
    REPO_ROOT / "src/mjlab_microduck/tasks/single_leg_reference_xgoduck.json")
DEFAULT_FIXED = (
    REPO_ROOT.parent / "xgoduck-sim/out/xgoduck_swing_envelope_head88_both.json")
EVAL_SCRIPT = REPO_ROOT / "scripts/eval_clean_stance.py"
ROBOT_XML = (
    REPO_ROOT / "src/mjlab_microduck/robot/xgoduck/"
    "robot_allcollisions_backlash.xml")

TOL = 1e-6
EXPECTED_DEADBAND_M = 0.004
EXPECTED_TILT_MAX_DEG = 42.0
# Matches XGODUCK_STAND_Z in robot/xgoduck_constants.py; the constants module
# imports mjlab, so the value is repeated here for the pure reference check.
STAND_Z = 0.139158
# soft_joint_pos_limit_factor in robot/xgoduck_constants.py.
SOFT_LIMIT_FACTOR = 0.9

# Values from the superseded 0.9-soft / microduck poses.  None may remain in
# the Real task's reference, config or evaluator.
STALE_TOKENS = ("8.918", "8.927", "31.5", "0.15556", "0.1368")

STALE_FILES = (
    ("reference", DEFAULT_REFERENCE),
    ("task __init__", REPO_ROOT / "src/mjlab_microduck/tasks/__init__.py"),
    ("task env cfg",
     REPO_ROOT / "src/mjlab_microduck/tasks/microduck_single_leg_env_cfg.py"),
    ("task mdp", REPO_ROOT / "src/mjlab_microduck/tasks/single_leg_mdp.py"),
    ("eval", EVAL_SCRIPT),
)

# S1 (hold from the reference pose).  Short assist fade as in S1a; the assist
# must stay enabled, so XGODUCK_ASSIST=0 is not allowed here.  The switches
# are pinned explicitly so an ambient export (e.g. a leftover XGODUCK_ASSIST=0
# in the shell) cannot silently change the run.
S1_COMMAND = (
    "XGODUCK_REFERENCE_RESET_FRACTION=1.0 XGODUCK_LIFT_SCALE_FIXED=1.0 "
    "XGODUCK_ASSIST=1 XGODUCK_ASSIST_FADE=1000 "
    "XGODUCK_CAPTURE_OBS=1 XGODUCK_HEIGHT_DEFICIT=1 "
    "XGODUCK_TRUNK_MIN=0.130 XGODUCK_PUSH_MAX=0.05 "
    "XGODUCK_ACTION_DELAY=0 uv run --frozen train "
    "Mjlab-SingleLeg-Flat-XgoDuck-Real "
    "--env.scene.num-envs 4096 --env.seed 42 --agent.seed 42 "
    "--agent.max-iterations 2000 --agent.save-interval 250 "
    "--agent.run-name xg_real_s1_hold"
)

S1_ENV = {
    "XGODUCK_REFERENCE_RESET_FRACTION": "1.0",
    "XGODUCK_LIFT_SCALE_FIXED": "1.0",
    "XGODUCK_ASSIST": "1",
    "XGODUCK_ASSIST_FADE": "1000",
    "XGODUCK_CAPTURE_OBS": "1",
    "XGODUCK_HEIGHT_DEFICIT": "1",
}

S1_FLAGS = {
    "--env.scene.num-envs": "4096",
    "--agent.max-iterations": "2000",
    "--agent.run-name": "xg_real_s1_hold",
}


def _close(a: float, b: float, tol: float = TOL) -> bool:
    return (math.isfinite(float(a)) and math.isfinite(float(b))
            and abs(float(a) - float(b)) <= tol)


def check_reference(fixed: dict, reference: dict,
                    stand_z: float = STAND_Z) -> list[str]:
    """Reference JSON values vs the frozen solve's tidy pose."""
    problems: list[str] = []
    for side in ("right", "left"):
        if side not in fixed or "tidy" not in fixed[side]:
            problems.append(f"fixed JSON missing {side}.tidy")
            continue
        if side not in reference:
            problems.append(f"reference JSON missing {side}")
            continue
        tidy = fixed[side]["tidy"]
        ref = reference[side]
        joints = ref.get("joint_overrides", {})
        if len(joints) != 14:
            problems.append(
                f"{side}: reference has {len(joints)} joint overrides, "
                "expected 14")
        for i in range(14):
            got = joints.get(str(i))
            want = math.radians(float(tidy["joints_deg"][i]))
            if got is None or not _close(got, want):
                problems.append(
                    f"{side}: joint {i} reference {got!r} != fixed "
                    f"{want:.9f} rad")
        for ref_key, fix_key in (("root_roll_deg", "roll_deg"),
                                 ("root_pitch_deg", "pitch_deg")):
            got = ref.get(ref_key)
            want = float(tidy[fix_key])
            if got is None or not _close(got, want):
                problems.append(
                    f"{side}: {ref_key} {got!r} != fixed {want}")
        got = ref.get("trunk_z")
        want = float(tidy["root_z_mm"]) / 1000.0
        if got is None or not _close(got, want):
            problems.append(
                f"{side}: trunk_z {got!r} != fixed root_z_mm/1000 {want}")
        margin_mm = float(tidy.get("margin_mm", float("nan")))
        if not margin_mm > EXPECTED_DEADBAND_M * 1000.0:
            problems.append(
                f"{side}: fixed margin {margin_mm:.3f} mm <= deadband "
                f"{EXPECTED_DEADBAND_M * 1000.0:.1f} mm: the reference pose "
                "would be penalised by capture_margin")
    got_stand = float(reference.get("stand_z", float("nan")))
    if not _close(got_stand, stand_z):
        problems.append(
            f"reference stand_z {got_stand} != XGODUCK_STAND_Z {stand_z}")
    stand_block = reference.get("stand", {})
    got_stand_z = float(stand_block.get("trunk_z", float("nan")))
    if not _close(got_stand_z, got_stand):
        problems.append("reference stand.trunk_z != stand_z")
    return problems


def load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_clean_stance", EVAL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_eval(reference: dict, eval_mod=None) -> list[str]:
    """The evaluator's default tilt gate and reference-derived hold heights."""
    mod = eval_mod if eval_mod is not None else load_eval_module()
    problems: list[str] = []
    if mod.TILT_MAX_DEG != EXPECTED_TILT_MAX_DEG:
        problems.append(
            f"eval TILT_MAX_DEG {mod.TILT_MAX_DEG} != "
            f"{EXPECTED_TILT_MAX_DEG}")
    args = mod.build_parser().parse_args(["--checkpoint", "x.pt"])
    if args.tilt_max != EXPECTED_TILT_MAX_DEG:
        problems.append(
            f"eval --tilt-max default {args.tilt_max} != "
            f"{EXPECTED_TILT_MAX_DEG}")
    left, right = mod.target_heights(reference, 1.0)
    if not _close(right, float(reference["right"]["trunk_z"])):
        problems.append(
            f"eval target height right {right} != reference "
            f"{reference['right']['trunk_z']}")
    if not _close(left, float(reference["left"]["trunk_z"])):
        problems.append(
            f"eval target height left {left} != reference "
            f"{reference['left']['trunk_z']}")
    return problems


def check_cfg(cfg, reference_path: Path, reference: dict,
              hold_z_targets=None) -> list[str]:
    """The Real task cfg's deadband, reference wiring, hold heights and gates."""
    if hold_z_targets is None:
        from mjlab_microduck.tasks.single_leg_mdp import _hold_z_targets
        hold_z_targets = _hold_z_targets

    problems: list[str] = []
    deadband = cfg.rewards["capture_margin"].params["deadband_m"]
    if deadband != EXPECTED_DEADBAND_M:
        problems.append(
            f"capture_margin deadband_m {deadband} != "
            f"{EXPECTED_DEADBAND_M}")
    want_ref = Path(reference_path).resolve()
    hold_ref = Path(
        cfg.rewards["single_leg_hold"].params["reference_path"]).resolve()
    if hold_ref != want_ref:
        problems.append(
            f"single_leg_hold reference_path {hold_ref} != {want_ref}")
    reset_ref = Path(
        cfg.events["reset_single_leg_stance"].params["reference_path"]).resolve()
    if reset_ref != want_ref:
        problems.append(
            f"reset_single_leg_stance reference_path {reset_ref} != {want_ref}")
    left_z, right_z = hold_z_targets(str(reference_path))
    if not _close(left_z, float(reference["left"]["trunk_z"])):
        problems.append(
            f"hold_z left {left_z} != reference "
            f"{reference['left']['trunk_z']}")
    if not _close(right_z, float(reference["right"]["trunk_z"])):
        problems.append(
            f"hold_z right {right_z} != reference "
            f"{reference['right']['trunk_z']}")
    # The S1 recipe relies on these switches being on; an ambient
    # XGODUCK_ASSIST=0 / XGODUCK_CAPTURE_OBS=0 / XGODUCK_HEIGHT_DEFICIT=0
    # would otherwise silently change the task the gate just verified.
    if "single_leg_assist" not in cfg.events:
        problems.append(
            "single_leg_assist event missing (XGODUCK_ASSIST=0 in the "
            "environment?)")
    if "single_leg_assist" not in cfg.curriculum:
        problems.append(
            "single_leg_assist curriculum missing (XGODUCK_ASSIST=0 in the "
            "environment?)")
    if "single_leg_height_deficit" not in cfg.rewards:
        problems.append(
            "single_leg_height_deficit reward missing "
            "(XGODUCK_HEIGHT_DEFICIT=0 in the environment?)")
    actor = cfg.observations.get("actor")
    terms = getattr(actor, "terms", {}) if actor is not None else {}
    if "capture_point" not in terms:
        problems.append(
            "capture_point observation missing (XGODUCK_CAPTURE_OBS=0 in the "
            "environment?)")
    clip = cfg.actions["joint_pos"].clip
    if clip is not None:
        lo, hi = clip
        for side in ("right", "left"):
            joints = reference[side]["joint_overrides"]
            for i in range(14):
                q = float(joints[str(i)])
                if q < float(lo) or q > float(hi):
                    problems.append(
                        f"action clip [{lo}, {hi}] clamps {side} joint {i} "
                        f"= {q:.4f} rad")
    return problems


def check_task_cfg(reference_path: Path, reference: dict) -> list[str]:
    """Build the Real task cfg and run ``check_cfg`` on it."""
    from mjlab_microduck.tasks import _xgoduck_single_leg_real_cfg

    return check_cfg(
        _xgoduck_single_leg_real_cfg(), reference_path, reference)


def _parse_command(cmd: str):
    """(env assignments, --flags, positional tokens) from a shell command."""
    env: dict[str, str] = {}
    flags: dict[str, str] = {}
    positional: list[str] = []
    tokens = shlex.split(cmd)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            if "=" in tok:
                key, value = tok.split("=", 1)
                flags[key] = value
            elif i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                flags[tok] = tokens[i + 1]
                i += 1
            else:
                flags[tok] = ""
        elif re.match(r"^[A-Z_][A-Z0-9_]*=", tok):
            key, value = tok.split("=", 1)
            env[key] = value
        else:
            positional.append(tok)
        i += 1
    return env, flags, positional


def check_s1_command(cmd: str) -> list[str]:
    """The S1 command must pin the exact reset/lift/assist values."""
    env, flags, _ = _parse_command(cmd)
    problems: list[str] = []
    for key, want in S1_ENV.items():
        got = env.get(key)
        if got != want:
            problems.append(
                f"S1 command {key}={got!r}, expected {want!r}")
    for key, want in S1_FLAGS.items():
        got = flags.get(key)
        if got != want:
            problems.append(
                f"S1 command {key} {got!r}, expected {want!r}")
    return problems


def check_stale_tokens(paths=None) -> list[str]:
    """Forbid the superseded soft-solve values in the Real task's files."""
    problems: list[str] = []
    for label, path in (paths if paths is not None else STALE_FILES):
        path = Path(path)
        if not path.exists():
            problems.append(f"stale-token check: missing {label} ({path})")
            continue
        text = path.read_text(encoding="utf-8")
        for token in STALE_TOKENS:
            if token in text:
                problems.append(
                    f"stale token {token!r} in {label} ({path})")
    return problems


def check_consistency(fixed_path=None, reference_path=None) -> list[str]:
    """All gates; an empty list means the real-pose setup is consistent."""
    fixed_path = Path(fixed_path) if fixed_path else DEFAULT_FIXED
    reference_path = Path(reference_path) if reference_path else DEFAULT_REFERENCE
    if not fixed_path.exists():
        return [f"fixed JSON not found: {fixed_path}"]
    if not reference_path.exists():
        return [f"reference JSON not found: {reference_path}"]
    fixed = json.loads(fixed_path.read_text(encoding="utf-8"))
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    # Import the task package first: mjlab's plugin loader pulls
    # mjlab_microduck.tasks on the first mjlab import, and importing
    # robot.xgoduck_constants before that makes it a circular import.
    problems += check_task_cfg(reference_path, reference)
    from mjlab_microduck.robot.xgoduck_constants import XGODUCK_STAND_Z

    problems += check_reference(
        fixed, reference, stand_z=float(XGODUCK_STAND_Z))
    problems += check_eval(reference)
    problems += check_s1_command(S1_COMMAND)
    problems += check_stale_tokens()
    return problems


_HIP_YAW_RE = re.compile(
    r'<joint[^>]*name="(left_hip_yaw|right_hip_yaw)"[^>]*range="([^"]+)"')


def _hip_yaw_ranges() -> dict[str, tuple[float, float]]:
    text = ROBOT_XML.read_text(encoding="utf-8")
    out: dict[str, tuple[float, float]] = {}
    for match in _HIP_YAW_RE.finditer(text):
        lo, hi = (float(x) for x in match.group(2).split())
        out[match.group(1)] = (lo, hi)
    return out


def action_limit_notes(reference_path=None) -> list[str]:
    """Record how the reference's support yaw sits against the action limits."""
    from mjlab_microduck.tasks import _xgoduck_single_leg_real_cfg
    from mjlab_microduck.tasks.single_leg_mdp import POLICY_JOINT_NAMES

    reference_path = (
        Path(reference_path) if reference_path else DEFAULT_REFERENCE)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    cfg = _xgoduck_single_leg_real_cfg()
    notes = [
        f"action joint_pos clip={cfg.actions['joint_pos'].clip!r} "
        "(None means targets are never clamped; reset writes qpos directly)",
    ]
    ranges = _hip_yaw_ranges()
    for side, joint in (("right", "right_hip_yaw"),
                        ("left", "left_hip_yaw")):
        index = POLICY_JOINT_NAMES.index(joint)
        q = float(reference[side]["joint_overrides"][str(index)])
        lo, hi = ranges[joint]
        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        soft_lo = center - SOFT_LIMIT_FACTOR * half
        soft_hi = center + SOFT_LIMIT_FACTOR * half
        beyond = q < soft_lo or q > soft_hi
        notes.append(
            f"{side} support {joint} = {math.degrees(q):.2f} deg; "
            f"hard [{math.degrees(lo):.2f}, {math.degrees(hi):.2f}], "
            f"soft {SOFT_LIMIT_FACTOR} "
            f"[{math.degrees(soft_lo):.2f}, {math.degrees(soft_hi):.2f}]"
            + (" (at the hard limit, outside the soft limit: the "
               "dof_pos_limits reward sees the reference pose beyond soft)"
               if beyond else ""))
    return notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fixed", default=None,
        help=f"frozen solve JSON (default: {DEFAULT_FIXED})")
    ap.add_argument(
        "--reference", default=None,
        help=f"reference JSON (default: {DEFAULT_REFERENCE})")
    args = ap.parse_args(argv)
    problems = check_consistency(args.fixed, args.reference)
    if problems:
        for problem in problems:
            print(f"problem: {problem}")
        return 1
    for note in action_limit_notes(args.reference):
        print(f"note: {note}")
    print("consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
