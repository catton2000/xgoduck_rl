"""Model real actuator lag in training, with a ramp or a per-episode random range.

Measured on the duck 2026-12-21/22: the servos follow the commanded joint targets
with a 4-5 frame lag (80-100 ms at 50 Hz; cross-correlation r=0.82-0.89 on the
50 Hz trace). The inverted pendulum's time constant is sqrt(h/g) ~ 115 ms, so that
lag alone turns a 89%-success policy into a 0%-success one.

Two training modes:
- curriculum (default): the curriculum term calls `set_delay_steps` and the ring
  buffer applies a scalar delay;
- random range (`XGODUCK_ACTION_DELAY_RANGE=lo-hi`): every env samples a lag at
  reset and keeps it for the episode; the ring buffer applies the per-env lag.
A fixed delay (`fixed=True`, evaluation) pins the scalar delay and ignores the
curriculum.
"""
from __future__ import annotations

import torch

MAX_DELAY_STEPS = 12
_current = 0.0
_fixed = None          # when set, the curriculum cannot change the delay
_range: tuple[int, int] | None = None   # per-episode random range (lo, hi)
_env_lags: torch.Tensor | None = None   # per-env lag in frames (float)
_installed = False


def parse_lag_range(spec: str) -> tuple[int, int]:
    """Parse 'lo-hi' into (lo, hi) frames; 0 <= lo <= hi <= MAX_DELAY_STEPS."""
    parts = str(spec).strip().split("-")
    if len(parts) != 2:
        raise ValueError(
            f"bad lag range {spec!r}; expected 'lo-hi' with "
            f"0 <= lo <= hi <= {MAX_DELAY_STEPS}")
    try:
        lo, hi = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(
            f"bad lag range {spec!r}; expected 'lo-hi' with "
            f"0 <= lo <= hi <= {MAX_DELAY_STEPS}") from None
    if not (0 <= lo <= hi <= MAX_DELAY_STEPS):
        raise ValueError(
            f"bad lag range {spec!r}; expected 'lo-hi' with "
            f"0 <= lo <= hi <= {MAX_DELAY_STEPS}")
    return lo, hi


def parse_range_stages(spec: str) -> list[tuple[int, int, int]]:
    """Parse 'lo-hi@iter,...' into [(lo, hi, iter), ...] (iter from run start)."""
    tokens = [t.strip() for t in str(spec).split(",") if t.strip()]
    if not tokens:
        raise ValueError(f"empty lag range stages {spec!r}")
    stages: list[tuple[int, int, int]] = []
    for tok in tokens:
        parts = tok.split("@")
        if len(parts) != 2:
            raise ValueError(
                f"bad lag range stage {tok!r}; expected 'lo-hi@iter'")
        lo, hi = parse_lag_range(parts[0])
        try:
            it = int(parts[1])
        except ValueError:
            raise ValueError(
                f"bad lag range stage {tok!r}; iteration must be an int"
            ) from None
        if it < 0:
            raise ValueError(
                f"bad lag range stage {tok!r}; iteration must be >= 0")
        stages.append((lo, hi, it))
    if stages[0][2] != 0:
        raise ValueError(
            f"bad lag range stages {spec!r}; first stage must start at 0")
    for prev, cur in zip(stages, stages[1:]):
        if cur[2] <= prev[2]:
            raise ValueError(
                f"bad lag range stages {spec!r}; iterations must increase")
    return stages


def configure_delay(steps: float = 0.0, fixed: bool = False,
                    lag_range: tuple[int, int] | None = None) -> None:
    """Set the module state without patching mjlab (also used by tests)."""
    global _fixed, _range, _current, _env_lags
    _env_lags = None
    if lag_range is not None:
        lo, hi = int(lag_range[0]), int(lag_range[1])
        if not (0 <= lo <= hi <= MAX_DELAY_STEPS):
            raise ValueError(
                f"bad lag range {lag_range!r}; expected 0 <= lo <= hi <= "
                f"{MAX_DELAY_STEPS}")
        _range = (lo, hi)
        _fixed = None
        _current = 0.5 * (lo + hi)
    elif fixed:
        _range = None
        _fixed = float(steps)
        _current = float(steps)
    else:
        _range = None
        _fixed = None
        _current = float(steps or 0.0)


def set_delay_steps(steps: float) -> None:
    """Set the active action delay in control frames (0 disables).

    Ignored in fixed mode or random-range mode, so an evaluation that pins the
    delay (or a per-episode random range) is not overridden by the curriculum.
    """
    global _current
    if _fixed is not None or _range is not None:
        return
    _current = float(max(0.0, min(float(MAX_DELAY_STEPS), steps)))


def current_delay_steps() -> float:
    return _current


def set_delay_range(low: int, high: int) -> None:
    """Update the active random range (frames); no-op outside range mode."""
    global _range, _current
    if _fixed is not None or _range is None:
        return
    lo, hi = int(low), int(high)
    if not (0 <= lo <= hi <= MAX_DELAY_STEPS):
        raise ValueError(
            f"bad lag range {(lo, hi)!r}; expected 0 <= lo <= hi <= "
            f"{MAX_DELAY_STEPS}")
    _range = (lo, hi)
    _current = 0.5 * (lo + hi)


def current_delay_range() -> tuple[int, int] | None:
    return _range


def current_env_lags() -> torch.Tensor | None:
    return _env_lags


def gather_delayed(frames: torch.Tensor, index: int, lags) -> torch.Tensor:
    """Per-env action from `lag` frames ago (frames: (MAX, N, D))."""
    n = torch.as_tensor(lags, device=frames.device).round().long().clamp(
        0, frames.shape[0] - 1)
    rows = (int(index) - n) % frames.shape[0]
    cols = torch.arange(frames.shape[1], device=frames.device)
    return frames[rows, cols]


def sample_env_lags(num_envs: int, env_ids, low: int, high: int,
                    device) -> torch.Tensor:
    """Sample per-env lags in [low, high] for `env_ids` and store them."""
    global _env_lags
    if env_ids is None or isinstance(env_ids, slice):
        ids = torch.arange(int(num_envs), device=device, dtype=torch.long)
    else:
        ids = torch.as_tensor(env_ids, device=device, dtype=torch.long)
    lags = torch.randint(int(low), int(high) + 1, (ids.numel(),),
                         device=device).float()
    if (_env_lags is None or _env_lags.numel() != int(num_envs)
            or _env_lags.device != lags.device):
        _env_lags = torch.zeros(int(num_envs), dtype=torch.float32,
                                device=device)
    _env_lags[ids] = lags
    return lags


def set_env_lags(env_ids, lags) -> None:
    """Store per-env lags (frames) for `env_ids` (None/slice = all)."""
    global _env_lags
    lags = torch.as_tensor(lags).float()
    if env_ids is None or isinstance(env_ids, slice):
        _env_lags = lags.clone()
        return
    ids = torch.as_tensor(env_ids, dtype=torch.long)
    if _env_lags is None or _env_lags.numel() <= int(ids.max()):
        size = int(ids.max()) + 1
        _env_lags = torch.zeros(size, dtype=torch.float32)
    _env_lags[ids] = lags.to(_env_lags.device)


def reset_env_lags(env, env_ids, low: int | None = None,
                   high: int | None = None) -> None:
    """Reset event: resample per-env lags for the reset envs.

    Without ``low``/``high`` the current random range is used (so a range
    curriculum can change it over time).
    """
    if low is None or high is None:
        if _range is None:
            raise ValueError("no active lag range for reset_env_lags")
        low, high = _range
    sample_env_lags(int(env.num_envs), env_ids, int(low), int(high), env.device)


def install_action_delay(steps: float | None = None, fixed: bool = False,
                         lag_range: tuple[int, int] | None = None) -> None:
    """Patch ActionManager once; `steps` seeds the active delay.

    fixed=True pins the delay (evaluation); lag_range=(lo, hi) samples a
    per-episode random lag for every env; otherwise the curriculum term
    `set_delay_steps` ramps the scalar delay during training.
    """
    global _installed
    if steps is None:
        steps = MAX_DELAY_STEPS if lag_range is None else 0.0
    configure_delay(steps=steps, fixed=fixed, lag_range=lag_range)
    if _installed:
        return
    from mjlab.managers.action_manager import ActionManager
    original = ActionManager.process_action

    def process_action_delayed(self, action):
        buf = getattr(self, "_xgoduck_delay_buf", None)
        if buf is None or buf[0].shape[1:] != action.shape:
            buf = [torch.zeros((MAX_DELAY_STEPS, *action.shape),
                               dtype=action.dtype, device=action.device), 0]
            self._xgoduck_delay_buf = buf
        frames, i = buf
        frames[i] = action
        if _range is not None:
            if _env_lags is not None and _env_lags.numel() == action.shape[0]:
                lags = _env_lags.to(action.device)
            else:
                lags = torch.zeros(action.shape[0], device=action.device)
            src = gather_delayed(frames, i, lags)
        else:
            n = int(round(_current))
            src = frames[(i - n) % MAX_DELAY_STEPS]
        buf[1] = (i + 1) % MAX_DELAY_STEPS
        return original(self, src)

    ActionManager.process_action = process_action_delayed
    _installed = True
    if _range is not None:
        print(f"[action_delay] installed (max {MAX_DELAY_STEPS} frames), "
              f"random {_range[0]}-{_range[1]} frames")
    else:
        print(f"[action_delay] installed (max {MAX_DELAY_STEPS} frames), "
              f"active {_current}")
