"""Pure helpers for the single-leg stand task (no torch / env dependency)."""
import json
import math
from pathlib import Path

LEG_LEFT = (0, 1, 2, 3, 4)
LEG_RIGHT = (9, 10, 11, 12, 13)
NECK_PITCH, HEAD_PITCH, HEAD_YAW, HEAD_ROLL = 5, 6, 7, 8


def _int_overrides(entry: dict) -> dict:
    return {int(k): float(v)
            for k, v in (entry.get("joint_overrides") or {}).items()}


def mirror_reference(right: dict) -> dict:
    """Full mirror of a right-support reference entry (policy joint order).

    Legs swap and negate; neck/head pitch are copied, head yaw/roll negated;
    the root roll and lateral shift are mirrored. Used to build the JSON left
    pose from the measured right pose, and independently checked by tests.
    """
    source = _int_overrides(right)
    mirrored = {}
    for i in LEG_LEFT:
        mirrored[i] = -source.get(9 + i, 0.0)
    for i in LEG_RIGHT:
        mirrored[i] = -source.get(i - 9, 0.0)
    mirrored[NECK_PITCH] = source.get(NECK_PITCH, 0.0)
    mirrored[HEAD_PITCH] = source.get(HEAD_PITCH, 0.0)
    mirrored[HEAD_YAW] = -source.get(HEAD_YAW, 0.0)
    mirrored[HEAD_ROLL] = -source.get(HEAD_ROLL, 0.0)
    out = dict(right)
    out["joint_overrides"] = {str(k): mirrored[k] for k in sorted(mirrored)}
    out["root_roll_deg"] = -float(right.get("root_roll_deg", 21.8))
    out["trunk_shift_mm"] = -float(right.get("trunk_shift_mm", 0.0))
    # Pitch and the fore-aft x are NOT mirrored.
    out["root_pitch_deg"] = float(right.get("root_pitch_deg", -3.0))
    out["trunk_x_mm"] = float(right.get("trunk_x_mm", 0.0))
    if "trunk_z" in right:
        out["trunk_z"] = float(right["trunk_z"])
    return out


def reference_root(keyframes: dict, right_support: bool) -> dict:
    """The per-side reference pose + root state selected by the command side."""
    side = "right" if right_support else "left"
    entry = keyframes[side]
    # Legacy fallbacks for reference files written before the root measurement
    # carried roll/pitch; the current JSON always stores both.
    default_roll = 21.8 if right_support else -21.8
    return {
        "side": side,
        "roll_deg": float(entry.get("root_roll_deg", default_roll)),
        "pitch_deg": float(entry.get("root_pitch_deg", -3.0)),
        "trunk_x_mm": float(entry.get("trunk_x_mm", 0.0)),
        "trunk_shift_mm": float(entry.get("trunk_shift_mm", 0.0)),
        "trunk_z": float(entry["trunk_z"]),
        "joint_overrides": _int_overrides(entry),
    }


def reset_root_offsets(keyframes: dict, right_support: bool) -> dict:
    """Per-side reset root offsets (metres/degrees), CPU-testable."""
    root = reference_root(keyframes, right_support)
    return {
        "x_m": root["trunk_x_mm"] / 1000.0,
        "y_m": root["trunk_shift_mm"] / 1000.0,
        "z_m": root["trunk_z"],
        "roll_deg": root["roll_deg"],
        "pitch_deg": root["pitch_deg"],
    }


def quat_from_euler(roll_deg: float, pitch_deg: float = 0.0,
                    yaw_deg: float = 0.0) -> tuple:
    """(w, x, y, z) quaternion for a roll/pitch/yaw (degrees), ZYX order."""
    r = math.radians(float(roll_deg)) * 0.5
    p = math.radians(float(pitch_deg)) * 0.5
    y = math.radians(float(yaw_deg)) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )

DEFAULT_KEYFRAMES_PATH = Path(__file__).resolve().parent / "single_leg_reference.json"


def load_keyframes(path=DEFAULT_KEYFRAMES_PATH) -> dict:
    """Read and validate the keyframe JSON; missing files stay FileNotFoundError."""
    target = Path(path)
    try:
        data = json.loads(target.read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'invalid keyframe file {target}: {exc}') from None
    if not isinstance(data, dict):
        raise ValueError(f'keyframes in {target} must be a JSON object')
    return data


def select_keyframe(keyframes: dict, lift: float, side: float) -> dict:
    """Return the stand keyframe when lift < 0.5, otherwise left/right by side."""
    if float(lift) < 0.5:
        stand = keyframes.get('stand')
        if stand is not None:
            return stand
        return {'joint_overrides': {}, 'trunk_shift_mm': 0.0,
                'trunk_z': float(keyframes.get('stand_z', 0.0))}
    key = 'right' if float(side) >= 0.5 else 'left'
    try:
        return keyframes[key]
    except KeyError:
        raise ValueError(f'keyframes missing {key!r}') from None


def encode_command(lift: bool, side: int) -> tuple[float, float, float]:
    """Encode the runtime command: [lift_flag, side, 0]."""
    if type(side) is bool or side not in (0, 1, 0.0, 1.0):
        raise ValueError('side must be 0 or 1')
    return (1.0 if lift else 0.0, float(side), 0.0)


def blend(stand: dict, single: dict, alpha: float) -> dict:
    """Linear blend of numeric fields; non-numeric fields switch at alpha >= 0.5."""
    a = max(0.0, min(1.0, float(alpha)))
    out = {}
    for key in set(stand) | set(single):
        s = stand.get(key)
        t = single.get(key)
        if (isinstance(s, (int, float)) and not isinstance(s, bool)
                and isinstance(t, (int, float)) and not isinstance(t, bool)):
            out[key] = float(s) + a * (float(t) - float(s))
        else:
            out[key] = t if a >= 0.5 else s
    return out
