"""Portable single-leg balance teacher for the XgoDuck.

The controller is the one specified in
``docs/single-leg-balance-controller.md``: shift the trunk 12 mm toward the
support foot over 1.5 s, then lift the swing foot 20 mm over 0.5 s, and while
holding, feed back the trunk roll on the support hip plus a lateral
counterweight on the swing foot. It is the teacher that will be distilled into
an RL policy, so it must run in three places:

* the sim sandbox (MuJoCo on the workstation),
* mjlab / MuJoCo Warp during demonstration collection,
* eventually the Arduino UNO Q runtime, which has neither MuJoCo nor mjlab.

Joint angles come from :mod:`single_leg_analytic_ik` (no ``mj_forward``).
Importing this module touches only the standard library, NumPy and that module;
``mujoco`` is reached lazily, and only when the default MJCF-backed geometry is
requested. Passing an explicit ``chains`` dict (built with
:func:`~single_leg_analytic_ik.leg_chain_from_data`), ``root_xyz`` and
``q14_stand`` makes construction MuJoCo-free as well.

Control law
-----------
``t`` is seconds since the maneuver began (``t_since_lift`` in the interface,
i.e. since the lift task was started)::

    shift(t) = clamp(t / shift_s, 0, 1)
    lift(t)  = clamp((t - shift_s) / lift_s, 0, 1)

    root_y   = root_stand_y + shift_sign * shift_m * shift(t)
    dy       = +(k_sw * roll + kd_sw * roll_rate) * lift(t)   # world +y
    target[swing] = stand_foot[swing] + [0, dy, lift_m * lift(t)]
    target[support] = stand_foot[support]
    q        = solve_leg(both legs, root_xyz=root, targets)
    q[support_hip_roll] += roll_feedback_sign * (kp * roll + kd * roll_rate)
    q[support_ankle]    += pitch_sign * (kp_pitch * pitch + kd_pitch * pitch_rate)

Sign conventions (measured on the model, not assumed):

* ``shift_sign`` points from the world origin toward the support foot
  (``+1`` for the left leg, ``-1`` for the right leg).
* ``dy`` lives on the world y axis and is the same for both support sides. It
  is *not* mirrored per leg: mirroring it drags the swing foot back down
  (touch fraction 0.77-0.86 in the records).
* The hip-roll joints of both legs rotate about the same world axis
  (``+x``; only hip pitch/knee/ankle are mirrored), so the roll feedback has
  the same sign on both legs. ``HIP_ROLL_FEEDBACK_SIGN`` documents this; the
  replay check in ``xgoduck-sim/tools/check_teacher.py`` pins it down
  numerically for both support sides.

Validation status
-----------------
Portability is verified: a subprocess that blocks ``mujoco``/``mjlab`` loads
this file directly, builds it from the serialized chains and calls
:meth:`SingleLegTeacher.targets`. The *joint-only* sandbox replay does **not**
pass the delivery gate (held 30 s, but swing touch 1.00 and roll 12.7 deg on
both legs): the original validation ran in a harness whose IK called
``LegIK.apply`` and therefore reset the free joint to the commanded root and
upright attitude on every tick. No joint-angle command can reproduce that
state write, so treat this module as an executable transcription of the
documented law, not as a re-validated controller.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

try:  # inside the mjlab package
    from .single_leg_analytic_ik import (
        LEG_SIDES,
        leg_chain,
        leg_chain_from_data,
        solve_leg,
        stand_q14,
        stand_root,
    )
except ImportError:  # loaded straight from this file: no package context
    def _load_sibling(module_name: str):
        key = f"_single_leg_teacher_{module_name}"
        cached = sys.modules.get(key)
        if cached is not None:
            return cached
        path = Path(__file__).resolve().with_name(f"{module_name}.py")
        spec = importlib.util.spec_from_file_location(key, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        # Register before exec: dataclasses resolves annotations via sys.modules.
        sys.modules[key] = module
        spec.loader.exec_module(module)
        return module

    _ik = _load_sibling("single_leg_analytic_ik")
    LEG_SIDES = _ik.LEG_SIDES
    leg_chain = _ik.leg_chain
    leg_chain_from_data = _ik.leg_chain_from_data
    solve_leg = _ik.solve_leg
    stand_q14 = _ik.stand_q14
    stand_root = _ik.stand_root

# Number of actuators in the policy vector (left leg, head, right leg).
Q14_DIM = 14
LEGS = ("L", "R")

# Roll feedback sign per support leg. Both hip-roll joints turn about world +x
# (mujoco: left_hip_roll and right_hip_roll both report axis [1, 0, 0] in the
# STAND pose), so the sign that stabilises the replay is the same on both
# legs. Measured, not assumed: the opposite/mirrored signs diverge within a
# few seconds in `xgoduck-sim/tools/check_teacher.py`.
HIP_ROLL_FEEDBACK_SIGN = {"L": 1.0, "R": 1.0}

SHIFT_SIGN = {"L": 1.0, "R": -1.0}


def _ramp(t: float, duration: float) -> float:
    """Linear 0 -> 1 ramp over ``duration`` seconds, clamped at both ends."""
    if duration <= 0.0:
        return 1.0 if t >= 0.0 else 0.0
    return float(np.clip(t / duration, 0.0, 1.0))


class SingleLegTeacher:
    """Feedback controller that holds a single-leg stand at 50 Hz.

    Parameters
    ----------
    side:
        ``"L"`` / ``"R"`` support leg; the other foot lifts.
    shift_m, shift_s, lift_m, lift_s:
        The validated maneuver: 12 mm trunk shift over 1.5 s *before* the
        swing foot rises 20 mm over 0.5 s. Do not reorder the phases or reduce
        the shift: the 22.5 mm geometric shift is out of reach, and lifting
        first makes the foot stomp back down.
    kp, kd:
        Trunk-roll feedback on the support hip roll (rad/rad, rad/(rad/s)).
    k_sw, kd_sw:
        Swing-foot lateral counterweight on world y (m/rad, m/(rad/s)),
        scaled by the lift progress.
    kp_pitch, kd_pitch:
        Support-ankle pitch feedback (rad/rad, rad/(rad/s)), mirrored per
        support leg. Carried over from the demo harness; set both to 0 for
        the bare documented law.
    chains, root_xyz, q14_stand, pitch_ref:
        Optional stand geometry. ``chains`` may map each leg to a ``LegChain``
        or to the plain-JSON dict from ``LegChain.to_data()``. Supplying all of
        them avoids any MuJoCo access; without them the default MJCF-backed
        geometry is read (lazily) from ``single_leg_analytic_ik``.
    """

    def __init__(
        self,
        side: str,
        shift_m: float = 0.012,
        shift_s: float = 1.5,
        lift_m: float = 0.020,
        lift_s: float = 0.5,
        kp: float = 1.0,
        kd: float = 0.1,
        k_sw: float = 0.10,
        kd_sw: float = 0.02,
        kp_pitch: float = 0.8,
        kd_pitch: float = 0.05,
        *,
        chains=None,
        root_xyz=None,
        q14_stand=None,
        pitch_ref=None,
    ):
        if side not in LEG_SIDES:
            raise ValueError(f"side must be one of {sorted(LEG_SIDES)}, got {side!r}")
        if shift_m < 0.0 or lift_m < 0.0:
            raise ValueError("shift_m/lift_m must be non-negative")

        self.side = side
        self.swing = "R" if side == "L" else "L"
        self.shift_m = float(shift_m)
        self.shift_s = float(shift_s)
        self.lift_m = float(lift_m)
        self.lift_s = float(lift_s)
        self.kp = float(kp)
        self.kd = float(kd)
        self.k_sw = float(k_sw)
        self.kd_sw = float(kd_sw)
        self.kp_pitch = float(kp_pitch)
        self.kd_pitch = float(kd_pitch)

        if chains is None:
            self.chains = {leg: leg_chain(leg) for leg in LEGS}   # reads the MJCF
        else:
            self.chains = {}
            for leg in LEGS:
                chain = chains[leg]
                if isinstance(chain, dict):
                    chain = leg_chain_from_data(chain)
                if chain.leg != leg:
                    raise ValueError(
                        f"chain is for leg {chain.leg!r}, but leg={leg!r} was requested")
                self.chains[leg] = chain

        self.root_stand = np.asarray(
            stand_root() if root_xyz is None else root_xyz, dtype=float).reshape(3)
        self.q_stand = [float(v) for v in (
            stand_q14() if q14_stand is None else q14_stand)]
        if len(self.q_stand) != Q14_DIM:
            raise ValueError(f"q14_stand must have {Q14_DIM} values, got {len(self.q_stand)}")

        # Stand foot targets and sole-pitch anchors, taken from the same chains
        # the solver uses (no extra MuJoCo call, even on the default path).
        self.stand_foot = {
            leg: self.chains[leg].foot_position(self.root_stand, self.q_stand)
            for leg in LEGS
        }
        if pitch_ref is None:
            self.pitch_ref = {
                leg: self.chains[leg].foot_pitch(self.root_stand, self.q_stand)
                for leg in LEGS
            }
        else:
            self.pitch_ref = {leg: float(pitch_ref[leg]) for leg in LEGS}

        hip_roll = self.chains[side].solved_links[0]
        if hip_roll.name != f"{LEG_SIDES[side]}_hip_roll":
            raise ValueError(f"unexpected first solved joint: {hip_roll.name!r}")
        self.support_roll_slot = int(hip_roll.q14_index)
        self.roll_limits = (float(hip_roll.lo), float(hip_roll.hi))
        ankle = self.chains[side].solved_links[3]
        if ankle.name != f"{LEG_SIDES[side]}_ankle":
            raise ValueError(f"unexpected ankle joint: {ankle.name!r}")
        self.support_ankle_slot = int(ankle.q14_index)
        self.ankle_limits = (float(ankle.lo), float(ankle.hi))
        self.pitch_sign = 1.0 if side == "L" else -1.0
        self.roll_feedback_sign = HIP_ROLL_FEEDBACK_SIGN[side]
        self.shift_sign = SHIFT_SIGN[side]
        # Slots the leg IK never touches: hip yaws (0, 9) and head (5..8).
        self.fixed_slots = (0, 5, 6, 7, 8, 9)

        self.last_residual = {leg: 0.0 for leg in LEGS}

    # -- phase bookkeeping --------------------------------------------------

    @property
    def duration(self) -> float:
        """Seconds from the start of the shift to the end of the lift."""
        return self.shift_s + self.lift_s

    def shift_progress(self, t: float) -> float:
        return _ramp(float(t), self.shift_s)

    def lift_progress(self, t: float) -> float:
        return _ramp(float(t) - self.shift_s, self.lift_s)

    # -- control ------------------------------------------------------------

    def targets(self, t_since_lift: float, roll: float, roll_rate: float,
                q14=None, *, pitch: float = 0.0, pitch_rate: float = 0.0) -> list[float]:
        """Return the 14 absolute joint angles (policy order, radians).

        ``t_since_lift`` is the time since the single-leg maneuver started, in
        seconds: the shift ramps over ``[0, shift_s]`` and the lift over
        ``[shift_s, shift_s + lift_s]``. ``roll`` and ``roll_rate`` are the
        trunk roll (rad, positive = right side down) and its rate (rad/s)
        about world x. ``q14`` is the current joint vector; its eight leg
        joints seed the IK, while the yaw/neck/head joints are commanded at
        the stand pose.

        ``pitch``/``pitch_rate`` carry the optional support-ankle pitch
        stabiliser inherited from ``demos/single_leg_stand.py``. Leaving them
        at zero keeps the documented interface exactly; the sandbox replay
        shows the trunk otherwise pitches forward and falls in a few seconds.
        """
        t = float(t_since_lift)
        shift_p = self.shift_progress(t)
        lift_p = self.lift_progress(t)

        root = self.root_stand.copy()
        root[1] += self.shift_sign * self.shift_m * shift_p

        if q14 is None:
            q = np.array(self.q_stand, dtype=float)
        else:
            q = np.array(q14, dtype=float).reshape(Q14_DIM).copy()
        # The joints the IK does not solve (both hip yaws and the four
        # neck/head joints) are commanded at the stand keyframe. Passing the
        # *measured* neck angle through is a runaway in the sandbox: the neck
        # sags, the sag is re-commanded, and the duck face-plants in ~2.5 s.
        # The validated harness also kept this vector at the stand pose, so
        # ``q14`` only seeds the eight leg joints.
        for slot in self.fixed_slots:
            q[slot] = self.q_stand[slot]

        # World-y counterweight on the swing foot, scaled in with the lift.
        dy = (self.k_sw * float(roll) + self.kd_sw * float(roll_rate)) * lift_p

        for leg in LEGS:
            target = self.stand_foot[leg].copy()
            if leg == self.swing:
                target[1] += dy
                target[2] += self.lift_m * lift_p
            q, residual = solve_leg(
                leg, root, target, q, self.pitch_ref[leg], chain=self.chains[leg])
            q = np.asarray(q, dtype=float)
            self.last_residual[leg] = float(residual)

        # Trunk-roll feedback on the support hip, clamped to the joint range
        # (at kp=1 this deliberately rides the limit at large roll).
        correction = self.kp * float(roll) + self.kd * float(roll_rate)
        lo, hi = self.roll_limits
        slot = self.support_roll_slot
        q[slot] = float(np.clip(
            q[slot] + self.roll_feedback_sign * correction, lo, hi))

        # Optional support-ankle pitch feedback, sign mirrored per support leg.
        if self.kp_pitch or self.kd_pitch:
            ankle = self.support_ankle_slot
            a_lo, a_hi = self.ankle_limits
            correction = self.pitch_sign * (
                self.kp_pitch * float(pitch) + self.kd_pitch * float(pitch_rate))
            q[ankle] = float(np.clip(q[ankle] + correction, a_lo, a_hi))

        return [float(v) for v in q]
