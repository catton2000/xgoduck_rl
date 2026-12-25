"""Model real actuator lag in training, with a ramp.

Measured on the duck 2026-12-21/22: the servos follow the commanded joint targets
with a 4-5 frame lag (80-100 ms at 50 Hz; cross-correlation r=0.82-0.89 on the
50 Hz trace). The inverted pendulum's time constant is sqrt(h/g) ~ 115 ms, so that
lag alone turns a 89%-success policy into a 0%-success one.

Training from scratch with the full lag modelled did NOT learn the task in 8000
iterations, while the same task without lag is demonstrably learnable (model_500).
So the delay is ramped: the curriculum term calls `set_delay_steps` and the ring
buffer always holds MAX_DELAY_STEPS frames, applying the one from n steps ago.
"""
from __future__ import annotations

MAX_DELAY_STEPS = 12
_current = 0.0
_fixed = None          # when set, the curriculum cannot change the delay
_installed = False


def set_delay_steps(steps: float) -> None:
    """Set the active action delay in control frames (0 disables).

    Ignored in fixed mode, so an evaluation that pins the delay is not overridden
    by the training curriculum term.
    """
    global _current
    if _fixed is not None:
        return
    _current = float(max(0.0, min(float(MAX_DELAY_STEPS), steps)))


def current_delay_steps() -> float:
    return _current


def install_action_delay(steps: float = MAX_DELAY_STEPS, fixed: bool = False) -> None:
    """Patch ActionManager once; `steps` seeds the active delay.

    fixed=True pins the delay (evaluation); fixed=False lets the curriculum term
    `set_delay_steps` ramp it during training.
    """
    global _installed, _current, _fixed
    if fixed:
        _fixed = float(steps)
        _current = float(steps)
    else:
        _current = float(steps)
    if _installed:
        return
    from mjlab.managers.action_manager import ActionManager
    original = ActionManager.process_action

    def process_action_delayed(self, action):
        buf = getattr(self, "_xgoduck_delay_buf", None)
        if buf is None or buf[0][0].shape != action.shape:
            buf = [[action.clone() for _ in range(MAX_DELAY_STEPS)], 0]
            self._xgoduck_delay_buf = buf
        frames, i = buf
        frames[i] = action.clone()
        n = int(round(_current))
        src = frames[(i - n) % MAX_DELAY_STEPS] if n > 0 else action
        buf[1] = (i + 1) % MAX_DELAY_STEPS
        return original(self, src)

    ActionManager.process_action = process_action_delayed
    _installed = True
    print(f"[action_delay] installed (max {MAX_DELAY_STEPS} frames), active {_current}")
