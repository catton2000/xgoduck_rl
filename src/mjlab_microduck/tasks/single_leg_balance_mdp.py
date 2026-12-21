"""Single-leg *balance* terms: no keyframe pose tracking anywhere.

The old single-leg task pinned the swing leg to a keyframe pose. That removed
the one actuator a one-leg stance actually needs: the swing leg as a moving
counterweight. This module keeps the runtime command layout ([lift_flag,
side, 0]) but lets the swing leg go wherever balance requires.
"""

import torch

from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

from .single_leg_mdp import (
    SingleLegCommand,
    SingleLegCommandCfg,
    _foot_contact_magnitude,
    _foot_force_norm,
    _swing_clear_time,
)


def slew_alpha(alpha: torch.Tensor, target: torch.Tensor, dt: float,
               ramp_s: float = 2.0) -> torch.Tensor:
    """Linear ramp of the lift blend, clamped to [0, 1]."""
    step = dt / max(float(ramp_s), 1e-6)
    return (alpha + (target - alpha).clamp(-step, step)).clamp(0.0, 1.0)


class BalanceCommand(SingleLegCommand):
    """``[lift_flag, side, 0]`` with a plain slew, no knee seeding.

    ``SingleLegCommand`` seeds alpha from the swing knee so that a resumed
    run does not snap the foot into a pose. There is no pose here, and the
    seeding would bias the first instant of every episode toward the knee
    angle the keyframe happened to have.
    """

    def compute(self, dt: float) -> None:
        UniformVelocityCommand.compute(self, dt)
        self._alpha = slew_alpha(self._alpha, self.vel_command_b[:, 0], dt,
                                 self._ramp_s)


class BalanceCommandCfg(SingleLegCommandCfg):
    class_type: type = BalanceCommand

    def build(self, env) -> BalanceCommand:
        # The parent's build() hardcodes SingleLegCommand and ignores
        # class_type, so inheriting it silently keeps the knee seeding.
        return BalanceCommand(self, env)


def stand_gate(alpha: torch.Tensor) -> torch.Tensor:
    """1 while standing, 0 once the lift command has fully ramped in."""
    return (1.0 - alpha).clamp(0.0, 1.0)


def stage_value(stages, step: int) -> float:
    """Value of the last stage whose step threshold has been reached."""
    value = float(stages[0]["value"]) if stages else 0.0
    for stage in stages:
        if step >= int(stage["step"]):
            value = float(stage["value"])
    return value


def set_swing_relief_threshold(env, env_ids, stages) -> dict:
    """Tighten the swing-foot load ceiling over training.

    At 4 N the relief term paid 75% credit with the foot still carrying 1 N,
    so there was little left to gain by unloading it. Ramping the ceiling
    down to 0.5 N turns "lift the foot" from a 25% bonus into the only way to
    keep collecting.
    """
    value = stage_value(stages, int(getattr(env, "common_step_counter", 0)))
    term_cfg = env.reward_manager.get_term_cfg("swing_force_relief")
    term_cfg.params["max_force_n"] = value
    return {"swing_relief_max_force_n": value}


def stomp_severity(force: torch.Tensor, free_force_n: float = 0.5,
                   full_force_n: float = 2.5) -> torch.Tensor:
    """0 below the free load, 1 at full_force_n and above."""
    span = max(float(full_force_n) - float(free_force_n), 1e-6)
    return ((force - float(free_force_n)) / span).clamp(0.0, 1.0)


def swing_stomp_penalty(env, command_name: str, free_force_n: float = 0.5,
                        full_force_n: float = 2.5) -> torch.Tensor:
    """Penalise swing-foot impacts, gated by the lift command.

    ``swing_force_relief`` is clamped at zero below the ceiling, so before
    this term a 50 N stomp cost exactly as much as a 2 N touch. The eval
    measures the peak over the whole window, and that peak is what kept
    every checkpoint at a few percent: the foot was mostly clear but
    slammed down now and then.
    """
    force = _foot_force_norm(env)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5
    swing_idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                            torch.ones_like(side, dtype=torch.long))
    f = force.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
    return alpha * stomp_severity(f, free_force_n, full_force_n)


def stand_height_anchor(env, command_name: str, stand_z: float,
                        std_m: float = 0.02) -> torch.Tensor:
    """Reward the standing trunk height at all times.

    Height is not a pose: the trunk must not collapse while the swing leg is
    free to go wherever balance needs it. Gating this to the stand phase (as
    the first version did) left the lift phase with nothing keeping the body
    up, and the 2000-iteration run tilted to 45 deg and propped itself on the
    swing foot instead of lifting it.
    """
    z = (env.scene["robot"].data.root_link_pos_w[:, 2]
         - env.scene.terrain.env_origins[:, 2])
    z = torch.nan_to_num(z, nan=0.0)
    return torch.exp(-((z - stand_z) / std_m) ** 2)


def stand_pose_anchor(env, command_name: str,
                      std: float = 0.5) -> torch.Tensor:
    """Gentle pull toward the stock STAND pose, gated the same way.

    This is the default standing pose, not a single-leg keyframe: the swing
    leg is only anchored while the lift command is off.
    """
    from .single_leg_mdp import _servo_default_joint_pos, _servo_joint_pos

    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    asset = env.scene["robot"]
    q = _servo_joint_pos(env, asset)
    stand = _servo_default_joint_pos(env, asset)
    match = torch.exp(-(((q - stand) / std) ** 2).mean(dim=-1))
    return stand_gate(alpha) * match


def swing_foot_clear_time(env, command_name: str,
                          target_s: float = 1.0) -> torch.Tensor:
    """Sustained contact-free time, gated by the lift command.

    Same shape as ``single_leg_mdp.swing_foot_clear`` but without its site
    height term: the site height difference between the feet is dominated by
    body roll once the support foot tilts, so it paid for leaning rather
    than lifting.
    """
    contact = _foot_contact_magnitude(env)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5
    clear = _swing_clear_time(env, contact, side)
    return alpha * (clear / max(float(target_s), 1e-6)).clamp(0.0, 1.0)


def _sustained(env, swing_contact: torch.Tensor) -> torch.Tensor:
    """Continuous seconds the swing foot has been loading the ground."""
    key = "_single_leg_contact_time"
    step_key = "_single_leg_contact_step"
    if not hasattr(env, key):
        setattr(env, key, torch.zeros(env.num_envs, device=env.device))
        setattr(env, step_key, -1)
    if getattr(env, step_key) != int(env.common_step_counter):
        prev = getattr(env, key)
        dt = float(env.step_dt)
        setattr(env, key, torch.where(swing_contact, prev + dt,
                                      torch.zeros_like(prev)))
        setattr(env, step_key, int(env.common_step_counter))
    return getattr(env, key)


def swing_foot_grounded_terminated(env, command_name: str, force_n: float = 0.8,
                                   alpha_on: float = 0.99,
                                   min_contact_s: float = 0.06) -> torch.Tensor:
    """End the episode once the swing foot touches down at full lift.

    2026-12-20: the swing foot was only *rewarded* for staying clear, so the
    policy traded that reward away for a 4-5 Hz foot-tapping limit cycle that
    held in sim (10-13 deg tilt, swing load 1.10 N) and toppled to 100 deg on
    hardware in 0.6 s. The lift blend ``alpha`` ramps over 2 s, so gating on
    ``alpha >= alpha_on`` leaves the take-off window as grace and makes a
    genuine one-leg stance the only strategy that survives the hold.

    ``force_n`` sits above the measured 1.10 N tap mean and below a real
    weight-transfer touch-down; ``min_contact_s`` rejects single-sample noise.
    """
    # Plan 1: this constraint is only switched on after the policy can already
    # stand. With it armed from step 0 the 2026-12-20 run never learned a
    # stance at all: every episode ended by collapsing the trunk (final mix
    # trunk_too_low 1.0000) and swing_foot_down fired zero times in 18K.
    if not getattr(env, "_single_leg_swing_term_armed", False):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    contact = _foot_contact_magnitude(env)          # bool (N, 2)
    force = _foot_force_norm(env)                   # float (N, 2)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5                         # True = right support
    swing_idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                            torch.ones_like(side, dtype=torch.long))
    swing_touch = contact.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
    swing_force = force.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
    loaded = swing_touch | (swing_force > float(force_n))
    held = _sustained(env, loaded)
    return (alpha >= float(alpha_on)) & (held >= float(min_contact_s))


def set_swing_term_armed(env, env_ids, stages) -> dict:
    """Arm the swing-foot-contact termination once the stance is learnable.

    The 2026-12-20 run armed it from step 0 and the policy never learned to
    stand: it collapsed the trunk to escape the constraint (trunk_too_low
    1.0000, swing_foot_down never fired). The lift blend already has its own
    curriculum; this one delays the *hard* constraint until the duck can hold
    a stance at all, so the order is "learn to stand, then lose the tap".
    """
    armed = stage_value(stages, int(getattr(env, "common_step_counter", 0))) >= 0.5
    env._single_leg_swing_term_armed = armed
    return {"single_leg_swing_term_armed": int(armed)}
