"""Pure helpers for the single-leg stand task (no torch / env dependency)."""
import json
from pathlib import Path

DEFAULT_KEYFRAMES_PATH = Path(__file__).with_name('single_leg_keyframes.json')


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
