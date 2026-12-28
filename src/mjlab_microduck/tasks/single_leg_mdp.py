"""Single-leg stand command and reward terms for the XgoDuck task.

Command layout matches the deployment buffer: [lift_flag, side, 0], where
side=0 means left-leg support and side=1 means right-leg support. The side is
held while lift=1 so a hold cannot swap support legs mid-air.
"""

import math
from dataclasses import dataclass as _dataclass

import torch

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

from .mdp import (
    _sensor_any_contact,
    _servo_default_joint_pos,
    _servo_joint_pos,
)

_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
# 2026-12-28: pose reward covers the head joints too (the real head_yaw stops at
# about -92 deg; the free head drifted to -170 in S8). Conservative: all 14.
_POSE_JOINTS = _LEG_JOINTS + [5, 6, 7, 8]
# 2026-12-28: dedicated head pose term (the 1/14 share inside the pose reward
# did not pull the free head back to the reference in S10).
_HEAD_JOINTS = [5, 6, 7, 8]


@_dataclass(kw_only=True)
class LowPassJointPositionActionCfg(JointPositionActionCfg):
    """Joint-position action with the runtime firmware's per-step EMA filter.

    The deployed runtime smooths every 50 Hz target with
    ``filt = la * filt + (1 - la) * action`` (leg alpha 0.35). Training without
    it taught a foot orientation the runtime plant cannot reproduce.
    """

    la: float = 0.35

    def build(self, env: ManagerBasedRlEnv) -> "LowPassJointPositionAction":
        return LowPassJointPositionAction(self, env)


class LowPassJointPositionAction(JointPositionAction):
    def __init__(self, cfg: LowPassJointPositionActionCfg,
                 env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        self._env = env
        self._la = float(cfg.la)
        self._filtered = self._offset.clone()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._filtered.mul_(self._la).add_(self._processed_actions,
                                           alpha=1.0 - self._la)

    def apply_actions(self) -> None:
        encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
        target = self._filtered - encoder_bias
        sag = getattr(self._env, "_head_sag_rad", None)
        if sag is not None:
            target = apply_head_sag(target, sag)
        self._entity.set_joint_position_target(target,
                                               joint_ids=self._target_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._filtered[:] = self._offset
        else:
            self._filtered[env_ids] = self._offset[env_ids]

# Foot-mesh front-bottom vertex in the ankle body frame (computed from the
# XgoDuck MJCF: `left_foot_collision` / `right_foot_collision`).
_SOLE_POINTS = {
    # Lowest vertices of each foot collision mesh, in the ankle body frame
    # (parsed from assets/left_ankle.stl / right_ankle.stl). The sole is a
    # small flat pad; a single corner point overstates clearance whenever the
    # foot rolls.
    "left": (
        (0.021721, -0.031000, -0.035287),
        (0.021721, 0.017000, -0.035287),
        (0.021726, 0.018013, -0.035110),
        (0.021731, -0.032396, -0.034941),
        (0.022579, -0.032372, -0.034822),
        (0.022580, -0.031000, -0.035175),
        (0.022580, 0.017000, -0.035175),
        (0.022580, 0.017998, -0.034994),
    ),
    "right": (
        (0.021721, -0.017000, -0.035287),
        (0.021721, 0.031000, -0.035287),
        (0.021726, -0.018013, -0.035110),
        (0.021731, 0.032396, -0.034941),
        (0.022579, 0.032372, -0.034822),
        (0.022580, -0.017998, -0.034994),
        (0.022580, -0.017000, -0.035175),
        (0.022580, 0.031000, -0.035175),
    ),
}


def _rotate_batch(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate (N, K, 3) vectors by (N, K, 4) wxyz quaternions."""
    w = quat[..., 0:1]
    v = quat[..., 1:4]
    t = 2.0 * torch.cross(v, vec, dim=-1)
    return vec + w * t + torch.cross(v, t, dim=-1)


def toe_z(env: ManagerBasedRlEnv, asset) -> torch.Tensor:
    """(N, 2) lowest sole-point heights above the terrain, [left, right].

    Uses the minimum over the foot-sole mesh points (not one fixed corner) so
    foot roll cannot fake clearance.
    """
    ids, _ = asset.find_bodies(["ankle_left", "ankle_right"])
    ids = list(ids)
    pos = asset.data.body_link_pos_w[:, ids, :]
    quat = asset.data.body_link_quat_w[:, ids, :]
    out = []
    for i, side in enumerate(("left", "right")):
        pts = torch.tensor(_SOLE_POINTS[side], device=pos.device,
                           dtype=pos.dtype).unsqueeze(0)
        pts = pts.expand(pos.shape[0], -1, -1)
        q = quat[:, i, :].unsqueeze(1).expand(-1, pts.shape[1], -1)
        world = _rotate_batch(q, pts) + pos[:, i, :].unsqueeze(1)
        out.append(world[..., 2].min(dim=1).values)
    z = torch.stack(out, dim=1)
    return z - env.scene.terrain.env_origins[:, None, 2]


class SingleLegCommand(UniformVelocityCommand):
    """Posture command: [lift_flag, side, 0] with a slewed target blend."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._lift_prob = float(getattr(cfg, "lift_prob", 0.5))
        self._side_prob = float(getattr(cfg, "side_prob", 0.5))
        self._ramp_s = float(getattr(cfg, "ramp_s", 2.0))
        self._left_swing_knee = float(getattr(cfg, "left_swing_knee", 0.0))
        self._right_swing_knee = float(getattr(cfg, "right_swing_knee", 0.0))
        self._env_ref = env
        self._alpha = torch.zeros(self.num_envs, device=self.device)
        self._lift_scale = torch.ones(self.num_envs, device=self.device)
        # Side chosen by the just-run reference reset; consumed by the command
        # resample that mjlab performs after the reset events.
        self._reset_side = torch.full(
            (self.num_envs,), -1.0, device=self.device)
        # Reference-reset envs are teleported INTO the lifted pose, so their
        # alpha must be 1 at reset (the knee-based estimate reads near zero
        # because the measured swing knee is almost straight).
        self._alpha_reset = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    @property
    def alpha(self) -> torch.Tensor:
        return self._alpha

    @property
    def lift_scale(self) -> torch.Tensor:
        return self._lift_scale

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        prev = self.vel_command_b[env_ids]
        lift = (torch.rand(n, device=self.device) < self._lift_prob).float()
        side = (torch.rand(n, device=self.device) < self._side_prob).float()
        # Keep the support side while a hold is in progress.
        hold = (prev[:, 0] >= 0.5) & (lift >= 0.5)
        side = torch.where(hold, prev[:, 1], side)
        # A reference reset already posed the env; adopt its side and start a
        # lift so the command matches the stance. Consume the marker.
        fresh = self._reset_side[env_ids] >= 0.0
        if bool(fresh.any()):
            side = torch.where(fresh, self._reset_side[env_ids], side)
            lift = torch.where(fresh, torch.ones_like(lift), lift)
            self._reset_side[env_ids] = torch.where(
                fresh, torch.full_like(self._reset_side[env_ids], -1.0),
                self._reset_side[env_ids])
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_b[env_ids, 0] = lift
        self.vel_command_b[env_ids, 1] = side

    def _alpha_from_knee(self) -> torch.Tensor:
        asset = self._env_ref.scene["robot"]
        knees = _servo_joint_pos(self._env_ref, asset)
        stand = _servo_default_joint_pos(self._env_ref, asset)
        side = self.vel_command_b[:, 1] >= 0.5  # True = right support
        # Left support -> swing is the right knee (12); right support -> left (3).
        swing = torch.where(side, knees[:, 3], knees[:, 12])
        stand_swing = torch.where(side, stand[:, 3], stand[:, 12])
        target = torch.where(side, self._left_swing_knee, self._right_swing_knee)
        denom = (target - stand_swing).abs().clamp(min=1e-6)
        return ((swing - stand_swing) / (target - stand_swing)).clamp(0.0, 1.0)

    def compute(self, dt: float) -> None:
        super().compute(dt)
        fresh = self._env_ref.episode_length_buf <= 1
        if fresh.any():
            alpha_knee = self._alpha_from_knee()
            use_reset = fresh & getattr(
                self, "_alpha_reset", torch.zeros_like(fresh))
            if bool(use_reset.any()):
                alpha_knee = torch.where(
                    use_reset, torch.ones_like(alpha_knee), alpha_knee)
                self._alpha_reset[use_reset] = False
            self._alpha = torch.where(fresh, alpha_knee, self._alpha)
        step = dt / max(self._ramp_s, 1e-6)
        delta = self.vel_command_b[:, 0] - self._alpha
        self._alpha += torch.clamp(delta, -step, step)

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        pass


@_dataclass(kw_only=True)
class SingleLegCommandCfg(UniformVelocityCommandCfg):
    class_type: type = SingleLegCommand
    lift_prob: float = 0.5
    side_prob: float = 0.5
    ramp_s: float = 2.0
    left_swing_knee: float = 0.0
    right_swing_knee: float = 0.0

    def build(self, env: ManagerBasedRlEnv) -> SingleLegCommand:
        return SingleLegCommand(self, env)


def _targets(env, command_name, left_overrides, right_overrides):
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    alpha = alpha * getattr(term, "lift_scale", 1.0)
    asset = env.scene["robot"]
    stand = _servo_default_joint_pos(env, asset)
    left = stand.clone()
    right = stand.clone()
    for idx, value in left_overrides.items():
        left[:, int(idx)] = float(value)
    for idx, value in right_overrides.items():
        right[:, int(idx)] = float(value)
    side = cmd[:, 1] >= 0.5
    selected = torch.where(side.unsqueeze(-1), right, left)
    target = stand + alpha.unsqueeze(-1) * (selected - stand)
    return alpha, target, side, cmd


def _trunk_z(env, asset):
    return torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )


def single_leg_pose_match(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_overrides: dict,
    right_overrides: dict,
    joint_indices: list = _POSE_JOINTS,
    std: float = 0.5,
) -> torch.Tensor:
    asset = env.scene["robot"]
    _, target, _, _ = _targets(env, command_name, left_overrides, right_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


def single_leg_head_pose(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_overrides: dict,
    right_overrides: dict,
    joint_indices: list = _HEAD_JOINTS,
    std: float = 0.35,
) -> torch.Tensor:
    """Gaussian match of the 4 head joints to the reference (neck, head pitch, yaw, roll)."""
    asset = env.scene["robot"]
    _, target, _, _ = _targets(env, command_name, left_overrides, right_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


def single_leg_head_pose_l1(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_overrides: dict,
    right_overrides: dict,
    joint_indices: list = _HEAD_JOINTS,
) -> torch.Tensor:
    """Head L1 penalty to the reference: constant gradient far from the target
    (the gaussian head term is ~0 at the wrong-side limit, S11 right head)."""
    asset = env.scene["robot"]
    _, target, _, _ = _targets(env, command_name, left_overrides, right_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


def single_leg_pose_l1(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_overrides: dict,
    right_overrides: dict,
    joint_indices: list = _POSE_JOINTS,
) -> torch.Tensor:
    asset = env.scene["robot"]
    _, target, _, _ = _targets(env, command_name, left_overrides, right_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


def single_leg_height_gaussian(
    env: ManagerBasedRlEnv,
    command_name: str,
    stand_z: float,
    left_z: float,
    right_z: float,
    std: float = 0.02,
) -> torch.Tensor:
    alpha, _, side, _ = _targets(env, command_name, {}, {})
    single_z = torch.where(side, torch.full_like(alpha, right_z),
                           torch.full_like(alpha, left_z))
    target_z = stand_z + alpha * (single_z - stand_z)
    z = _trunk_z(env, env.scene["robot"])
    return torch.exp(-((z - target_z) / std) ** 2)


def single_leg_composite(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_overrides: dict,
    right_overrides: dict,
    joint_indices: list,
    stand_z: float,
    left_z: float,
    right_z: float,
    height_std: float = 0.03,
    pose_std: float = 0.4,
) -> torch.Tensor:
    height = single_leg_height_gaussian(env, command_name, stand_z, left_z,
                                        right_z, std=height_std)
    pose = single_leg_pose_match(env, command_name, left_overrides,
                                 right_overrides, joint_indices, std=pose_std)
    quat = env.scene["robot"].data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    return height * pose * cos_tilt.clamp(min=0.0, max=1.0)


def single_leg_height_deficit(
    env: ManagerBasedRlEnv,
    command_name: str,
    stand_z: float,
    left_z: float,
    right_z: float,
    deadband_m: float = 0.005,
) -> torch.Tensor:
    """Linear height deficit below the commanded hold height, in metres.

    The Gaussian height reward (std 20 mm), the stillness band (30 mm) and the
    hold bonus (15 mm) are all local: once the trunk sinks to 70-95 mm they pay
    ~0 and give no gradient back toward 137 mm. This term is linear in the
    deficit and zero at/above the target, so a sunk policy is still pushed up.
    Uses the same target convention as ``single_leg_height_gaussian`` /
    ``single_leg_stillness`` (``alpha`` already includes the lift-scale
    curriculum). ``_trunk_z`` maps NaN to 0, so a non-finite height produces
    the maximum deficit (penalised), never a free zero.
    """
    alpha, _, side, _ = _targets(env, command_name, {}, {})
    single_z = torch.where(side, torch.full_like(alpha, float(right_z)),
                           torch.full_like(alpha, float(left_z)))
    target_z = float(stand_z) + alpha * (single_z - float(stand_z))
    z = _trunk_z(env, env.scene["robot"])
    return torch.clamp(target_z - z - float(deadband_m), min=0.0)


def single_leg_stillness(
    env: ManagerBasedRlEnv,
    command_name: str,
    stand_z: float,
    left_z: float,
    right_z: float,
    lift_mm: float = 0.0,
    band_full: float = 0.012,
    band_zero: float = 0.03,
    vel_std: float = 0.05,
    tilt_full_deg: float = 25.0,
    tilt_zero_deg: float = 60.0,
) -> torch.Tensor:
    alpha, _, side, cmd = _targets(env, command_name, {}, {})
    single_z = torch.where(side, torch.full_like(alpha, right_z),
                           torch.full_like(alpha, left_z))
    target_z = stand_z + alpha * (single_z - stand_z)
    asset = env.scene["robot"]
    z = _trunk_z(env, asset)
    v = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0).norm(dim=-1)
    flag = cmd[:, 0]
    ramp_done = ((flag - getattr(env.command_manager.get_term(command_name),
                                 "alpha", alpha)).abs() < 0.02).float()

    err = torch.abs(z - target_z)
    t = torch.clamp((band_zero - err) / max(band_zero - band_full, 1e-6),
                    0.0, 1.0)
    z_gate = t * t * (3.0 - 2.0 * t)

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    cos_full = math.cos(math.radians(tilt_full_deg))
    cos_zero = math.cos(math.radians(tilt_zero_deg))
    u = torch.clamp((cos_tilt - cos_zero) / max(cos_full - cos_zero, 1e-6),
                    0.0, 1.0)
    tilt_gate = u * u * (3.0 - 2.0 * u)

    feet = toe_z(env, asset)
    swing = torch.where(side, feet[:, 0], feet[:, 1])
    support = torch.where(side, feet[:, 1], feet[:, 0])
    target_lift = alpha * (lift_mm / 1000.0)
    lift_gate = torch.where(
        target_lift > 1e-4,
        (swing - support > 0.5 * target_lift).float(),
        torch.ones_like(target_lift),
    )

    return (torch.exp(-((v / vel_std) ** 2)) * z_gate * tilt_gate
            * ramp_done * lift_gate)


def tilt_penalty(
    env: ManagerBasedRlEnv,
    deadband_deg: float = 3.0,
    full_scale_deg: float = 8.0,
) -> torch.Tensor:
    """Upright penalty with a deadband, saturating at `full_scale_deg`.

    ``1 - cos(tilt)`` is only ~0.01 at 8 deg, so it never shaped the tail of
    the tilt distribution. Zero inside the deadband (CoM shift needs a few
    degrees) and linear to 1.0 at `full_scale_deg`.
    """
    quat = env.scene["robot"].data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
    span = max(full_scale_deg - deadband_deg, 1e-3)
    return ((tilt_deg - deadband_deg) / span).clamp(min=0.0, max=1.0)


def return_upright(
    env: ManagerBasedRlEnv,
    command_name: str,
    std_deg: float = 5.0,
) -> torch.Tensor:
    """Upright reward active only while the command is STAND (lift≈0)."""
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    stand_gate = (1.0 - alpha).clamp(0.0, 1.0)
    quat = env.scene["robot"].data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
    return torch.exp(-(tilt_deg / std_deg) ** 2) * stand_gate


def swing_foot_height(
    env: ManagerBasedRlEnv,
    command_name: str,
    lift_mm: float,
) -> torch.Tensor:
    """Linear lift progress, gated by the (slewed) lift command.

    0 while the sole is on the floor, 1 at ``lift_mm``. A Gaussian with a
    10-20 mm std still paid ~0.4-1.0 at h=0, so the policy collected the
    stand reward and never explored the lift.
    """
    asset = env.scene["robot"]
    z = toe_z(env, asset)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    lift_scale = getattr(term, "lift_scale", 1.0)
    alpha = alpha * lift_scale
    side = cmd[:, 1] >= 0.5  # True = right support -> swing left (index 0)
    swing_idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                            torch.ones_like(side, dtype=torch.long))
    support_idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                              torch.zeros_like(side, dtype=torch.long))
    h = (z.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
         - z.gather(1, support_idx.unsqueeze(1)).squeeze(1))
    # Height curriculum: the target ramps with the lift_scale stage.
    target = (lift_scale * (lift_mm / 1000.0)).clamp(min=1e-6)
    return alpha * (h / target).clamp(0.0, 1.0)


def _foot_force_norm(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
    """(N, 2) per-foot contact force magnitude, ordered [left, right]."""
    sensor = env.scene.sensors[sensor_name]
    force = sensor.data.force
    if force.dim() == 2:  # (N, feet * 3)
        force = force.view(force.shape[0], -1, 3)
    return force.norm(dim=-1)



def single_leg_swing_contact_hold(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    force_max_n: float = 0.5,
    hold_s: float = 0.10,
    arm_clear_s: float = 0.05,
) -> torch.Tensor:
    """Terminate a hold whose swing foot keeps touching the ground.

    The 2026-12-23 microduck run collapsed into a grazing stance. The soft
    contact penalty could not stop it, so grazing must be non-survivable. The
    term is ARMED only after the swing foot has been clear for ``arm_clear_s``
    while the lift command is active: a stand reset (both feet loaded) and the
    lift transient must not terminate before the foot ever left the ground.
    Once armed, a contact above ``force_max_n`` for ``hold_s`` ends the episode.
    """
    cmd = env.command_manager.get_command(command_name)
    lift = cmd[..., 0]
    side = cmd[..., 1]
    force = _foot_force_norm(env)
    swing = torch.where(side >= 0.5, force[..., 0], force[..., 1])
    step_dt = float(env.step_dt)
    arm_frames = max(1, int(math.ceil(float(arm_clear_s) / step_dt)))
    hold_frames = max(1, int(math.ceil(float(hold_s) / step_dt)))

    def _state(name, dtype):
        state = getattr(env, name, None)
        if state is None or state.shape != swing.shape or state.device != swing.device:
            state = torch.zeros(swing.shape, dtype=dtype, device=swing.device)
            setattr(env, name, state)
        return state

    armed = _state("_single_leg_swing_armed", torch.bool)
    clear_count = _state("_single_leg_swing_clear", torch.long)
    hold_count = _state("_single_leg_swing_frames", torch.long)
    lifting = lift > 0.05
    clear = swing <= float(force_max_n)
    hold = swing > float(force_max_n)
    clear_count = torch.where(lifting & clear, clear_count + 1,
                              torch.zeros_like(clear_count))
    armed = armed | (clear_count >= arm_frames)
    armed = torch.where(lifting, armed, torch.zeros_like(armed))
    hold_count = torch.where(armed & hold, hold_count + 1,
                             torch.zeros_like(hold_count))
    env._single_leg_swing_armed = armed
    env._single_leg_swing_clear = clear_count
    env._single_leg_swing_frames = hold_count
    return armed & (hold_count >= hold_frames)


def reset_single_leg_swing_state(env: ManagerBasedRlEnv, env_ids) -> None:
    """Clear the swing-contact arming/counters when episodes reset."""
    if env_ids is None or isinstance(env_ids, slice):
        for name in ("_single_leg_swing_armed", "_single_leg_swing_clear",
                     "_single_leg_swing_frames"):
            state = getattr(env, name, None)
            if state is not None:
                state[:] = 0
        return
    for name in ("_single_leg_swing_armed", "_single_leg_swing_clear",
                 "_single_leg_swing_frames"):
        state = getattr(env, name, None)
        if state is not None:
            state[env_ids] = 0

def _foot_contact_magnitude(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_force_n: float = 0.5,
) -> torch.Tensor:
    """(N, 2) boolean foot-ground contact, ordered [left, right].

    `foot_contact_forces` flattens the per-foot 3-axis force into
    ``sign(f) * log1p(|f|)``, so gathering column 0/1 picked an x/y component,
    not a foot. Read the per-foot force vector and use its magnitude.
    """
    return _foot_force_norm(env, sensor_name) > min_force_n


def _stance_gate(
    env: ManagerBasedRlEnv,
    command_name: str,
    min_support_force_n: float = 0.5,
    full_support_force_n: float = 2.5,
    min_height_m: float = 0.095,
    full_height_m: float = 0.112,
    upright_deg: float = 20.0,
    fallen_deg: float = 50.0,
) -> torch.Tensor:
    """1.0 only while the robot is standing on a loaded support foot.

    A fallen robot has both feet in the air, so contact-gated rewards
    (`swing_foot_clear`, `swing_force_relief`) paid their maximum there: the
    iteration-500 policy of the 2026-12-17 run learned to lie on its back and
    collect them (trunk z 0.071 m, tilt 106 deg, head contact 63%). Clearance
    is only meaningful when the other foot actually carries the body, so gate
    every lift-related term on support load, trunk height and uprightness.
    """
    asset = env.scene["robot"]
    force = _foot_force_norm(env)
    cmd = env.command_manager.get_command(command_name)
    side = cmd[:, 1] >= 0.5  # True = right support (index 1)
    support_idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                              torch.zeros_like(side, dtype=torch.long))
    f_support = force.gather(1, support_idx.unsqueeze(1)).squeeze(1)
    load = ((f_support - min_support_force_n)
            / max(full_support_force_n - min_support_force_n, 1e-6)).clamp(0.0, 1.0)
    # Terrain-relative so the gate survives a terrain-origin z offset.
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    height = ((z - min_height_m)
              / max(full_height_m - min_height_m, 1e-6)).clamp(0.0, 1.0)
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
    upright = ((fallen_deg - tilt_deg)
               / max(fallen_deg - upright_deg, 1e-6)).clamp(0.0, 1.0)
    return load * height * upright


def support_foot_contact(
    env: ManagerBasedRlEnv,
    command_name: str,
) -> torch.Tensor:
    contact = _foot_contact_magnitude(env)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support (index 1)
    idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                      torch.zeros_like(side, dtype=torch.long))
    return contact.gather(1, idx.unsqueeze(1)).squeeze(1).float() * alpha


def swing_foot_contact_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
) -> torch.Tensor:
    contact = _foot_contact_magnitude(env)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support -> swing left (index 0)
    idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                      torch.ones_like(side, dtype=torch.long))
    return -contact.gather(1, idx.unsqueeze(1)).squeeze(1).float() * alpha


def _swing_clear_time(env, contact, side):
    """Continuous seconds the swing foot has been off the ground.

    Step-guarded so multiple reward terms share one timer per control step.
    """
    key = "_single_leg_clear_time"
    step_key = "_single_leg_clear_step"
    if not hasattr(env, key):
        setattr(env, key, torch.zeros(env.num_envs, device=env.device))
        setattr(env, step_key, -1)
    if getattr(env, step_key) != int(env.common_step_counter):
        swing_idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                                torch.ones_like(side, dtype=torch.long))
        swing_contact = contact.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
        prev = getattr(env, key)
        dt = float(env.step_dt)
        setattr(env, key, torch.where(swing_contact, torch.zeros_like(prev),
                                      prev + dt))
        setattr(env, step_key, int(env.common_step_counter))
    return getattr(env, key)


def swing_foot_clear(
    env: ManagerBasedRlEnv,
    command_name: str,
    site_lift_m: float = 0.02,
    upright_deg: float = 20.0,
    fallen_deg: float = 50.0,
) -> torch.Tensor:
    """Sustained contact-free lift reward, with a duration curriculum.

    The old binary gate gave no gradient between a loaded sole and the 0.5 N
    threshold; now the reward grows with consecutive clear time toward the
    curriculum target (0.2 s -> ...), gated by the command.
    """
    asset = env.scene["robot"]
    contact = _foot_contact_magnitude(env)  # (N, 2) bool, [left, right]
    ids, _ = asset.find_sites(["left_foot", "right_foot"])
    site_z = asset.data.site_pos_w[:, list(ids), 2]
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support -> swing left (index 0)
    swing_idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                            torch.ones_like(side, dtype=torch.long))
    support_idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                              torch.zeros_like(side, dtype=torch.long))
    site_h = (site_z.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
              - site_z.gather(1, support_idx.unsqueeze(1)).squeeze(1))
    progress = (site_h / max(site_lift_m, 1e-6)).clamp(0.0, 1.0)
    clear_time = _swing_clear_time(env, contact, side)
    target = float(getattr(env, "_single_leg_clear_target", 1.0))
    clear_frac = (clear_time / max(target, 1e-6)).clamp(0.0, 1.0)
    stance = _stance_gate(env, command_name, upright_deg=upright_deg,
                          fallen_deg=fallen_deg)
    return alpha * stance * clear_frac * (0.5 + 0.5 * progress)


def com_over_support(
    env: ManagerBasedRlEnv,
    command_name: str,
    std_m: float = 0.035,
    upright_deg: float = 20.0,
    fallen_deg: float = 50.0,
) -> torch.Tensor:
    """Reward the CoM projection over the support foot while lifting.

    The repo's ball-kick helper (`com_over_support_foot`) documents the exact
    failure we hit: a one-foot gesture from a two-foot stance keeps the CoM
    between the feet and tips as soon as the swing foot unloads. Select the
    support site per env from the command side.
    """
    asset = env.scene["robot"]
    ids, _ = asset.find_sites(["left_foot", "right_foot"])
    site_xy = asset.data.site_pos_w[:, list(ids), :2]
    com_xy = asset.data.root_com_pos_w[:, :2]
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support (site index 1)
    support_idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                              torch.zeros_like(side, dtype=torch.long))
    gather_idx = support_idx.view(-1, 1, 1).expand(-1, 1, 2)
    foot_xy = site_xy.gather(1, gather_idx).squeeze(1)
    dist2 = ((com_xy - foot_xy) ** 2).sum(dim=-1)
    stance = _stance_gate(env, command_name, upright_deg=upright_deg,
                          fallen_deg=fallen_deg)
    return alpha * stance * torch.exp(-dist2 / (std_m ** 2))


def swing_force_relief(
    env: ManagerBasedRlEnv,
    command_name: str,
    max_force_n: float = 4.0,
    upright_deg: float = 20.0,
    fallen_deg: float = 50.0,
) -> torch.Tensor:
    """Continuous unloading shaping: 0 at ``max_force_n``, 1 at zero load."""
    force = _foot_force_norm(env)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support -> swing left (index 0)
    swing_idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                            torch.ones_like(side, dtype=torch.long))
    f = force.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
    stance = _stance_gate(env, command_name, upright_deg=upright_deg,
                          fallen_deg=fallen_deg)
    return alpha * stance * (1.0 - f / max(max_force_n, 1e-6)).clamp(0.0, 1.0)


def support_foot_still(
    env: ManagerBasedRlEnv,
    command_name: str,
    std_mps: float = 0.02,
    upright_deg: float = 20.0,
    fallen_deg: float = 50.0,
) -> torch.Tensor:
    """Reward a planted support foot (horizontal ankle-body speed near zero)."""
    asset = env.scene["robot"]
    ids, _ = asset.find_bodies(["ankle_left", "ankle_right"])
    ids = list(ids)
    vel = asset.data.body_link_lin_vel_w[:, ids, :2]
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support (index 1)
    idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                      torch.zeros_like(side, dtype=torch.long))
    gather_idx = idx.view(-1, 1, 1).expand(-1, 1, 2)
    speed = vel.gather(1, gather_idx).squeeze(1).norm(dim=-1)
    stance = _stance_gate(env, command_name, upright_deg=upright_deg,
                          fallen_deg=fallen_deg)
    return torch.exp(-(speed / std_mps) ** 2) * alpha * stance


def head_ground_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "head_ground_contact",
) -> torch.Tensor:
    found = _sensor_any_contact(env, sensor_name)
    if found is None:
        return torch.zeros(env.num_envs, device=env.device)
    return -found.float()


def head_ground_terminated(
    env: ManagerBasedRlEnv,
    sensor_name: str = "head_ground_contact",
) -> torch.Tensor:
    """End the episode on any head/neck/trunk contact with the terrain.

    Propping the upper body on the floor is how the 2026-12-17 policy bought
    extra swing clearance; a one-frame contact counts, so leaning until the
    trunk grazes the ground is no longer a viable strategy.
    """
    found = _sensor_any_contact(env, sensor_name)
    if found is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return found


def set_lift_scale(env: ManagerBasedRlEnv, env_ids, stages: list) -> dict:
    step = int(getattr(env, "common_step_counter", 0))
    scale = 1.0
    for stage in stages:
        if step >= int(stage["step"]):
            scale = float(stage["scale"])
    term = env.command_manager.get_term("twist")
    if hasattr(term, "_lift_scale"):
        term._lift_scale[:] = scale
    return {"lift_scale": scale}


def set_clear_target(env: ManagerBasedRlEnv, env_ids, stages: list) -> dict:
    """Ramp the required continuous clear time (seconds) with a local clock.

    Stages are env steps measured from this run's first call, so resuming a
    run restarts the curriculum instead of inheriting the global counter.
    """
    key = "_single_leg_clear_start"
    counter = int(getattr(env, "common_step_counter", 0))
    if not hasattr(env, key):
        if counter == 0:
            # Env construction computes curricula before the runner restores
            # the resumed step counter; don't anchor the clock at 0.
            setattr(env, "_single_leg_clear_target",
                    float(stages[0]["scale"]) if stages else 1.0)
            return {"clear_target_s": float(getattr(env, "_single_leg_clear_target"))}
        setattr(env, key, counter)
    elapsed = counter - getattr(env, key)
    target = float(stages[0]["scale"]) if stages else 1.0
    for stage in stages:
        if elapsed >= int(stage["step"]):
            target = float(stage["scale"])
    setattr(env, "_single_leg_clear_target", target)
    return {"clear_target_s": target}


# ---------------------------------------------------------------------------
# 2026-12-22: three fixes for "the policy lifts but never holds".
# ---------------------------------------------------------------------------

POLICY_JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)


_HOLD_Z_TARGETS: dict[str, tuple[float, float]] = {}


def _hold_z_targets(reference_path=None):
    """Keyframe hold heights (left-support, right-support), cached per path."""
    from mjlab_microduck.tasks.single_leg_helpers import (
        DEFAULT_KEYFRAMES_PATH, load_keyframes)
    key = str(reference_path or DEFAULT_KEYFRAMES_PATH)
    if key not in _HOLD_Z_TARGETS:
        kf = load_keyframes(key)
        _HOLD_Z_TARGETS[key] = (float(kf["left"]["trunk_z"]), float(kf["right"]["trunk_z"]))
    return _HOLD_Z_TARGETS[key]


def single_leg_hold_bonus(
    env: ManagerBasedRlEnv,
    command_name: str,
    min_tilt_deg: float = 10.0,
    max_tilt_deg: float = 28.0,
    z_tol: float = 0.015,
    force_max_n: float = 0.5,
    reference_path=None,
) -> torch.Tensor:
    """Pay for actually HOLDING the one-leg stance.

    Every other term either pays for the lift (clearance, force relief) or punishes
    motion (tilt, action rate). Nothing paid for the hold itself, so "lift, lean and
    fall" scored about the same as "lift and hold" and the delayed policies learned
    the former. This term is 1.0 only while: the lift command is active, the swing
    foot carries < force_max_n, the body leans inside the working band, and the trunk
    sits within z_tol of the keyframe hold height.
    """
    asset = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    active = cmd[:, 0] > 0.5
    side = cmd[:, 1] >= 0.5
    # NOTE: the lean is a MEANS, not the goal. An earlier version required 10 deg <
    # tilt < 28 deg, copied from the trained pose, but the assistive force keeps the
    # trunk near upright, so the bonus never paid. Only cap the tilt to exclude falls.

    force = _foot_force_norm(env)
    swing_f = torch.where(side, force[:, 0], force[:, 1])
    q = asset.data.root_link_quat_w
    tilt = torch.rad2deg(torch.acos(torch.clamp(
        1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0)))
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    z_left, z_right = _hold_z_targets(reference_path)
    target = torch.where(side, torch.full_like(z, z_right), torch.full_like(z, z_left))
    ok = (active
          & (swing_f < force_max_n)
          & (tilt < max_tilt_deg)
          & ((z - target).abs() < z_tol))
    return ok.float()


def reset_to_single_leg_stance(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    fraction: float = 0.4,
    joint_noise_rad: float = 0.035,
    z_noise_m: float = 0.0,
    tilt_noise_deg: float = 1.0,
    asset_cfg=None,
    reference_path=None,
) -> None:
    """Start a fraction of episodes in the side-matched one-leg reference pose.

    The pose, root roll (right +21.8 deg, left -21.8 deg), pitch (-3.0 deg)
    and trunk height (136.8 mm) come from the reference JSON. Root x/y are
    global placement on a flat floor and are applied as 0. The
    pose side follows the command side: in evaluation the caller forces the
    command BEFORE ``reset`` (``env._single_leg_command_forced``); in training
    the reset picks a side and stores it on the command term, which consumes it
    during the command resample that runs after the reset events (mjlab resets
    commands after events, so reading ``cmd`` here would see the previous
    episode's side).

    Every episode otherwise begins in the two-foot stand, so the policy had to
    discover the weight shift, the lift AND the balance at once - the classic
    setup that fails for an unstable task whose stabilising tube is narrow.
    Starting some episodes inside the stance lets the policy learn to HOLD it
    first.
    """
    import math
    from mjlab_microduck.tasks.single_leg_helpers import (
        load_keyframes, reference_root, reset_root_offsets)

    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device)
    k = int(round(len(env_ids) * fraction))
    if k <= 0:
        return
    pick = env_ids[torch.randperm(len(env_ids), device=env.device)[:k]]

    name = getattr(asset_cfg, "name", "robot") if asset_cfg is not None else "robot"
    asset = env.scene[name]
    kf = load_keyframes(reference_path)
    left = reference_root(kf, False)
    right = reference_root(kf, True)
    left_root = reset_root_offsets(kf, False)
    right_root = reset_root_offsets(kf, True)

    # Side selection. Evaluation forces the command before reset; training
    # hands the chosen side to the command resample that runs after the reset
    # events (see SingleLegCommand._resample_command).
    term = env.command_manager.get_term("twist")
    cmd = env.command_manager.get_command("twist")
    if bool(getattr(env, "_single_leg_command_forced", False)):
        right_support = cmd[pick, 1] >= 0.5
    else:
        right_support = (torch.arange(k, device=env.device) % 2 == 0)
        if not hasattr(term, "_reset_side"):
            term._reset_side = torch.full(
                (env.num_envs,), -1.0, device=env.device)
        term._reset_side[pick] = right_support.to(torch.float32)
    if hasattr(term, "_alpha_reset"):
        term._alpha_reset[pick] = True

    # joints: keyframe values are in policy order; map by name into the asset order
    names = list(asset.joint_names)
    pol2asset = [names.index(n) for n in POLICY_JOINT_NAMES]
    default_jp = asset.data.default_joint_pos[pick].clone()
    default_jv = torch.zeros_like(default_jp)
    joint_limits = asset.data.joint_pos_limits[pick]
    for p_idx, a_idx in enumerate(pol2asset):
        noise = (torch.rand(k, device=env.device) * 2 - 1) * joint_noise_rad
        left_value = float(left["joint_overrides"].get(p_idx, 0.0))
        right_value = float(right["joint_overrides"].get(p_idx, 0.0))
        val = torch.where(
            right_support,
            torch.full((k,), right_value, device=env.device),
            torch.full((k,), left_value, device=env.device),
        )
        # Several reference joints sit on a hard limit (support hip yaw/roll,
        # head roll); clamp the noise so no episode starts beyond the limit.
        default_jp[:, a_idx] = torch.clamp(
            val + noise,
            min=joint_limits[:, a_idx, 0],
            max=joint_limits[:, a_idx, 1],
        )
    asset.write_joint_state_to_sim(default_jp, default_jv, env_ids=pick)

    # root: per-side reference roll / shift / height + small noise
    rs = asset.data.default_root_state[pick].clone()
    z_target = torch.where(
        right_support,
        torch.full((k,), float(right_root["z_m"]), device=env.device),
        torch.full((k,), float(left_root["z_m"]), device=env.device),
    )
    shift = torch.where(
        right_support,
        torch.full((k,), float(right_root["y_m"]), device=env.device),
        torch.full((k,), float(left_root["y_m"]), device=env.device),
    )
    # The reference roll and pitch are exact; only yaw gets <=1 deg noise.
    roll = torch.where(
        right_support,
        torch.full((k,), float(right_root["roll_deg"]), device=env.device),
        torch.full((k,), float(left_root["roll_deg"]), device=env.device),
    )
    pitch = torch.where(
        right_support,
        torch.full((k,), float(right_root["pitch_deg"]), device=env.device),
        torch.full((k,), float(left_root["pitch_deg"]), device=env.device),
    )
    yaw = (torch.rand(k, device=env.device) * 2 - 1) * tilt_noise_deg
    x_offset = torch.where(
        right_support,
        torch.full((k,), float(right_root["x_m"]), device=env.device),
        torch.full((k,), float(left_root["x_m"]), device=env.device),
    )
    terrain_z = env.scene.terrain.env_origins[:, 2][pick]
    rs[:, 0] = rs[:, 0] + x_offset
    rs[:, 1] = rs[:, 1] + shift
    rs[:, 2] = z_target + terrain_z + \
        (torch.rand(k, device=env.device) * 2 - 1) * z_noise_m
    half_r = torch.deg2rad(roll) * 0.5
    half_p = torch.deg2rad(pitch) * 0.5
    half_y = torch.deg2rad(yaw) * 0.5
    cr, sr = torch.cos(half_r), torch.sin(half_r)
    cp, sp = torch.cos(half_p), torch.sin(half_p)
    cy, sy = torch.cos(half_y), torch.sin(half_y)
    rs[:, 3:7] = torch.stack([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dim=-1)
    rs[:, 7:] = 0.0
    asset.write_root_state_to_sim(rs, env_ids=pick)


def _apply_delay_stage(stage: dict) -> float:
    """Apply one delay stage (fixed frames or lo/hi range); return effective value."""
    try:
        from mjlab_microduck import action_delay as _ad
        if "lo" in stage and "hi" in stage:
            _ad.set_delay_range(int(stage["lo"]), int(stage["hi"]))
        else:
            _ad.set_delay_steps(float(stage.get("steps", 0.0)))
        return float(_ad.current_delay_steps())
    except Exception:
        if "lo" in stage and "hi" in stage:
            return 0.5 * (int(stage["lo"]) + int(stage["hi"]))
        return float(stage.get("steps", 0.0))


def set_action_delay(env: ManagerBasedRlEnv, env_ids, stages: list) -> dict:
    """Ramp the modelled actuator delay (frames or random range) on this run's clock.

    Stages are `{"step", "steps"}` (fixed frames) or `{"step", "lo", "hi"}`
    (per-episode random range). The clock is anchored at the first call after
    the resumed step counter is restored (see set_clear_target); stages are env
    steps from that anchor.
    """
    key = "_single_leg_delay_start"
    counter = int(getattr(env, "common_step_counter", 0))
    if not hasattr(env, key):
        if counter == 0:
            # Env construction computes curricula before the runner restores
            # the resumed step counter; don't anchor the clock at 0.
            stage = stages[0] if stages else {"steps": 0.0}
            return {"action_delay_steps": _apply_delay_stage(stage)}
        setattr(env, key, counter)
    elapsed = counter - getattr(env, key)
    stage = stages[0] if stages else {"steps": 0.0}
    for cand in stages:
        if elapsed >= int(cand["step"]):
            stage = cand
    return {"action_delay_steps": _apply_delay_stage(stage)}


def set_assist_scale(env: ManagerBasedRlEnv, env_ids, stages: list) -> dict:
    """Linear ramp of the assistive force, on this run's own clock."""
    key = "_single_leg_assist_start"
    start = getattr(env, key, None)
    if start is None:
        start = int(getattr(env, "common_step_counter", 0))
        setattr(env, key, start)
    step = int(getattr(env, "common_step_counter", 0)) - start
    scale = float(stages[0]["scale"]) if stages else 0.0
    for i, stage in enumerate(stages):
        if step >= int(stage["step"]):
            if i + 1 < len(stages) and int(stages[i + 1]["step"]) > int(stage["step"]):
                nxt = stages[i + 1]
                u = (step - int(stage["step"])) / (int(nxt["step"]) - int(stage["step"]))
                scale = float(stage["scale"]) + u * (float(nxt["scale"]) - float(stage["scale"]))
            else:
                scale = float(stage["scale"])
    try:
        from mjlab_microduck import single_leg_assist
        single_leg_assist.set_scale(scale)
    except Exception:
        pass
    return {"assist_scale": scale}


# ---------------------------------------------------------------------------
# 2026-12-22: capture-point observation and the postural-control reward library
# (Zhou et al., arXiv 2608.00500). Without these a policy can only RECOVER balance
# by hopping or re-planting - it cannot PREVENT the loss.
# ---------------------------------------------------------------------------

def _xgoduck_height(env):
    asset = env.scene["robot"]
    return asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]


def capture_point_obs(env: ManagerBasedRlEnv, command_name: str = "twist") -> torch.Tensor:
    """(r, r_dot) in the base frame, relative to the support foot. 6 numbers."""
    from mjlab_microduck.tasks.single_leg_capture import capture_state
    r, rd = capture_state(env, command_name=command_name)
    return torch.cat([r, rd], dim=-1)


CONTACT_FORCE_N = 1.0     # paper: a foot is in contact above 1 N net force


def _capture_gate(
    env: ManagerBasedRlEnv,
    command_name: str,
    contact_force_n: float = CONTACT_FORCE_N,
):
    """Paper's g_t/ISS_t plus the task gate: (gate, single_support).

    Contact is the per-foot 3D net-force norm above the paper's 1 N threshold,
    read from the same sensor as `single_leg_hold_bonus` (`_foot_force_norm`).
    ``gate`` is 1.0 only while the lift command is active AND the commanded
    support foot is loaded, so the margin terms cannot penalise the two-foot
    stand. ``single_support`` is the paper's ISS_t (exactly one foot in
    contact) and also selects the paper's single- vs double-support constants.
    """
    cmd = env.command_manager.get_command(command_name)
    contact = _foot_force_norm(env) > contact_force_n
    side = cmd[:, 1] >= 0.5  # True = right support (index 1)
    support_idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                              torch.zeros_like(side, dtype=torch.long))
    support_loaded = contact.gather(1, support_idx.unsqueeze(1)).squeeze(1)
    active = cmd[:, 0] > 0.5
    gate = (active & support_loaded).float()
    single_support = contact.sum(dim=-1) == 1
    return gate, single_support


def _capture_world_state(env: ManagerBasedRlEnv, command_name: str):
    """`capture_state` rotated back to the world frame, plus the pendulum rate.

    The paper defines xi, the support polygon and the margin in the
    world/horizontal plane. `capture_state` returns the base-frame pair (the
    actor observation), and at the 22 deg stance lean the base-frame x axis
    mixes in the ~0.11 m CoM height: sin(22 deg) * 0.11 m ~ 41 mm, larger than
    the 24 mm half-sole. Rotating back (r_w = R r_b) removes it.
    """
    from mjlab_microduck.tasks.single_leg_capture import (
        capture_state, omega0, rotation_matrix)
    asset = env.scene["robot"]
    r_b, rd_b = capture_state(env, command_name=command_name)
    R = rotation_matrix(asset.data.root_link_quat_w)  # (N, 3, 3) body -> world
    r_w = torch.einsum('nij,nj->ni', R, r_b)
    rd_w = torch.einsum('nij,nj->ni', R, rd_b)
    # The paper's h_t is the proxy-CoM height; this code passes the trunk
    # height (they differ by a few mm here). Both are below the paper's 0.25 m
    # floor for this duck (~0.11 m), so omega is the same for every env and the
    # per-env-vs-batch-mean distinction is moot. Keep the value identical to
    # the audited one until a height above the floor is reachable.
    w0 = omega0(_xgoduck_height(env).mean())
    return r_w, rd_w, w0


def _capture_support_frame(env: ManagerBasedRlEnv, command_name: str,
                           r_w: torch.Tensor, rd_w: torch.Tensor,
                           single_support: torch.Tensor):
    """Paper's support centre and footprint for the support phase.

    `capture_state` and `_capture_world_state` use the commanded support FOOT
    in every phase. The paper's s_t is that foot's origin in single support,
    but the MEAN of both feet in double support, and the margin is taken to
    the support polygon. In a two-foot stand the two conventions differ by
    half the stance vector, which is enough to saturate the margin for a stance
    wider than ~36 mm. Keep the single-support frame and 24x18 mm sole, and in
    double support re-centre on the foot midpoint and widen the rectangle to
    the bounding box of both soles.

    Returns ``(r_w, rd_w, half_x, half_y)`` with the same shapes/order.
    """
    from mjlab_microduck.tasks.single_leg_capture import SOLE_HALF_X, SOLE_HALF_Y
    asset = env.scene["robot"]
    ids, _ = asset.find_sites(["left_foot", "right_foot"], preserve_order=True)
    ids = list(ids)
    p = asset.data.site_pos_w[:, ids, :]           # (N, 2, 3) [left, right]
    pd = asset.data.site_lin_vel_w[:, ids, :]
    cmd = env.command_manager.get_command(command_name)
    right = cmd[:, 1] >= 0.5                       # True = right support
    support_idx = torch.where(right, torch.ones_like(right, dtype=torch.long),
                              torch.zeros_like(right, dtype=torch.long))
    gather = support_idx.view(-1, 1, 1).expand(-1, 1, 3)
    s_sup = p.gather(1, gather).squeeze(1)         # the frame capture_state used
    sd_sup = pd.gather(1, gather).squeeze(1)
    s_mean = 0.5 * (p[:, 0] + p[:, 1])
    sd_mean = 0.5 * (pd[:, 0] + pd[:, 1])

    # Not exactly one contact -> double support. Rows with no contact at all
    # also land here, but the gate is zero for them, so the value is unused.
    double = (~single_support).unsqueeze(-1)
    r_w = torch.where(double, r_w + (s_sup - s_mean), r_w)
    rd_w = torch.where(double, rd_w + (sd_sup - sd_mean), rd_w)

    # Bounding rectangle of the two soles, centred on their midpoint.
    half_x = 0.5 * (p[:, 0, 0] - p[:, 1, 0]).abs() + SOLE_HALF_X
    half_y = 0.5 * (p[:, 0, 1] - p[:, 1, 1]).abs() + SOLE_HALF_Y
    half_x = torch.where(single_support, torch.full_like(half_x, SOLE_HALF_X), half_x)
    half_y = torch.where(single_support, torch.full_like(half_y, SOLE_HALF_Y), half_y)
    return r_w, rd_w, half_x, half_y


def capture_margin_penalty(env: ManagerBasedRlEnv, command_name: str = "twist",
                           deadband_m: float = 0.02, cap: float = 0.04,
                           double_deadband_m: float = 0.03,
                           contact_force_n: float = CONTACT_FORCE_N) -> torch.Tensor:
    """Paper P_MoS,t = g_t * min([delta - m]_+, 0.04), plus the task gate.

    The margin is world/horizontal, to the single-support sole in single
    support and to the both-soles rectangle about the foot midpoint in double
    support. delta is 0.02 m in single support and 0.03 m in double support.
    The term is zero unless the lift command is active and the support foot is
    loaded (the plan's training gate).
    """
    from mjlab_microduck.tasks.single_leg_capture import support_margin
    gate, single = _capture_gate(env, command_name, contact_force_n)
    r_w, rd_w, w0 = _capture_world_state(env, command_name)
    r_w, rd_w, half_x, half_y = _capture_support_frame(
        env, command_name, r_w, rd_w, single)
    m = support_margin(r_w, rd_w, w0, half_x, half_y)
    delta = torch.where(single, torch.full_like(m, deadband_m),
                        torch.full_like(m, double_deadband_m))
    return gate * torch.clamp(delta - m, min=0.0).clamp(max=cap)


def capture_ttb_penalty(env: ManagerBasedRlEnv, command_name: str = "twist",
                        reaction_s: float = 0.30, cap: float = 0.09,
                        double_reaction_s: float = 0.20,
                        contact_force_n: float = CONTACT_FORCE_N) -> torch.Tensor:
    """Paper P_TTB,t = g_t * min([tau - m / max(w0*||xi_xy - s_xy||, 0.01)]^2, 0.09).

    tau is 0.30 s in single support and 0.20 s in double support. The distance
    is horizontal (r already is support-relative, so ||xi_xy - s_xy|| is the
    horizontal norm of r + rdot/w0) and the 0.01 floor applies to the PRODUCT,
    as in the paper. The centre and footprint are the paper's per support
    phase (foot midpoint and both-soles rectangle in double support). Same
    lift/load gate as the margin term.
    """
    from mjlab_microduck.tasks.single_leg_capture import support_margin
    gate, single = _capture_gate(env, command_name, contact_force_n)
    r_w, rd_w, w0 = _capture_world_state(env, command_name)
    r_w, rd_w, half_x, half_y = _capture_support_frame(
        env, command_name, r_w, rd_w, single)
    m = support_margin(r_w, rd_w, w0, half_x, half_y)
    xi_xy = r_w[:, :2] + rd_w[:, :2] / w0
    dist = torch.linalg.vector_norm(xi_xy, dim=-1)
    T = m / torch.clamp(w0 * dist, min=0.01)
    tau = torch.where(single, torch.full_like(T, reaction_s),
                      torch.full_like(T, double_reaction_s))
    return gate * torch.clamp(tau - T, min=0.0).pow(2).clamp(max=cap)


def _action_ring(env):
    """Last three raw actions, updated once per env step.

    The paper initialises the action history to zero at every episode reset.
    The history lives on the env object: the old module-global keyed by
    `id(env)` aliased a recycled id (a new env inherited the dead one's
    history) and never reset, so the first step of each episode was free and a
    reset carried the previous episode's actions across.
    """
    am = env.action_manager
    a = getattr(am, "action", None)
    if a is None:
        a = getattr(am, "_action", None)
    if a is None:
        return None
    step = int(getattr(env, "common_step_counter", 0))
    if getattr(env, "_xg_act_step", None) != step:
        prev = getattr(env, "_xg_act_prev", None)
        if prev is None:
            prev = [torch.zeros_like(a), torch.zeros_like(a), torch.zeros_like(a)]
        prev = [a.clone(), prev[0], prev[1]]
        reset = getattr(env, "episode_length_buf", None)
        if reset is not None:
            # No `.any()` host sync: `where` is a no-op for envs that did not
            # just reset, and this runs every control step at 50 Hz.
            fresh = (reset <= 1).view(-1, 1)
            zero = torch.zeros_like(a)
            prev = [prev[0]] + [torch.where(fresh, zero, p) for p in prev[1:]]
        setattr(env, "_xg_act_prev", prev)
        setattr(env, "_xg_act_step", step)
    return getattr(env, "_xg_act_prev")


def stance_rate_penalty(env: ManagerBasedRlEnv, command_name: str = "twist",
                        ankle_w: float = 1.0, knee_w: float = 0.35,
                        contact_force_n: float = CONTACT_FORCE_N) -> torch.Tensor:
    """Ankle->knee->hip hierarchy: rate most on the ankle, less on the knee, none on the hip.

    Penalising the ankle's RATE rather than its use steers it toward smooth sustained
    torque that holds the CoM in place instead of chasing it - which is the limit cycle
    this duck's policies fall into. The paper gates P_J by ISS_t (exactly one foot
    in contact), so the two-foot stand pays nothing.
    """
    h = _action_ring(env)
    if h is None:
        return torch.zeros(env.num_envs, device=env.device)
    a, a1 = h[0], h[1]
    per_joint = (a - a1).pow(2)               # (N, 14)
    if per_joint.shape[-1] < 14:
        return torch.zeros(env.num_envs, device=env.device)
    cmd = env.command_manager.get_command(command_name)
    right = cmd[:, 1] >= 0.5                  # 1 = right support -> stance leg is the right
    ank = torch.where(right, per_joint[:, 13], per_joint[:, 4])
    kne = torch.where(right, per_joint[:, 12], per_joint[:, 3])
    _, single = _capture_gate(env, command_name, contact_force_n)
    return (ankle_w * ank + knee_w * kne) * single.float()


def action_jerk_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Second difference of the action: suppresses high-frequency chatter."""
    h = _action_ring(env)
    if h is None:
        return torch.zeros(env.num_envs, device=env.device)
    a, a1, a2 = h[0], h[1], h[2]
    return (a - 2.0 * a1 + a2).pow(2).sum(dim=-1)


def parse_com_offset_range(spec: str) -> float:
    """Parse XGODUCK_COM_OFFSET_RANGE (mm, '0' disables) into metres (0..0.02)."""
    try:
        value = float(str(spec).strip()) / 1000.0
    except (TypeError, ValueError):
        raise ValueError(
            f"bad XGODUCK_COM_OFFSET_RANGE {spec!r}; expected 0..20 (mm)") from None
    if not (0.0 <= value <= 0.02):
        raise ValueError(
            f"bad XGODUCK_COM_OFFSET_RANGE {spec!r}; expected 0..20 (mm)")
    return value


def sample_com_offset(env, env_ids, max_offset_m: float = 0.005) -> None:
    """Reset event: sample a per-env horizontal CoM offset (x, y) in +-max_offset_m."""
    buf = getattr(env, "_com_offset_xy", None)
    if buf is None:
        buf = torch.zeros(env.num_envs, 2, device=env.device)
        env._com_offset_xy = buf
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    buf[env_ids] = (torch.rand(n, 2, device=env.device) * 2.0 - 1.0) * float(max_offset_m)


def apply_com_offset_torque(env, env_ids=None, asset_cfg=None,
                            total_mass_kg: float = 0.8459,
                            gravity: float = 9.81) -> torch.Tensor:
    """Step event: emulate a horizontal CoM offset delta (body frame) by the
    equivalent torque about the body CoM: tau_world = (R delta) x (0, 0, -M g)."""
    off = getattr(env, "_com_offset_xy", None)
    zero = torch.zeros(env.num_envs, device=env.device)
    if off is None:
        return zero
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    delta_b = torch.zeros((env.num_envs, 3), device=env.device, dtype=quat.dtype)
    delta_b[:, 0] = off[:, 0]
    delta_b[:, 1] = off[:, 1]
    delta_w = quat_apply(quat, delta_b)
    f_g = torch.zeros_like(delta_w)
    f_g[:, 2] = -float(total_mass_kg) * float(gravity)
    tau = torch.cross(delta_w, f_g, dim=-1)
    bid = int(asset_cfg.body_ids[0])
    asset.write_external_wrench_to_sim(
        forces=torch.zeros((env.num_envs, 1, 3), device=env.device, dtype=tau.dtype),
        torques=tau.unsqueeze(1), body_ids=[bid])
    return zero


def parse_head_sag_range(spec: str) -> tuple[float, float]:
    """Parse XGODUCK_HEAD_SAG_DEG 'yaw,roll' (deg, '0' disables) into (rad, rad)."""
    text = str(spec).strip()
    if text == "0":
        return (0.0, 0.0)
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(
            f"bad XGODUCK_HEAD_SAG_DEG {spec!r}; expected 'yaw,roll' in 0..30 deg")
    try:
        yaw, roll = (float(part) for part in parts)
    except ValueError:
        raise ValueError(
            f"bad XGODUCK_HEAD_SAG_DEG {spec!r}; expected 'yaw,roll' in 0..30 deg") from None
    if not (0.0 <= yaw <= 30.0 and 0.0 <= roll <= 30.0):
        raise ValueError(
            f"bad XGODUCK_HEAD_SAG_DEG {spec!r}; expected 'yaw,roll' in 0..30 deg")
    return (math.radians(yaw), math.radians(roll))


def sample_head_sag(env, env_ids, max_yaw_rad: float = 0.0,
                    max_roll_rad: float = 0.0) -> None:
    """Reset event: per-env persistent head_yaw/head_roll sag toward zero (rad)."""
    buf = getattr(env, "_head_sag_rad", None)
    if buf is None:
        buf = torch.zeros(env.num_envs, 2, device=env.device)
        env._head_sag_rad = buf
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    buf[env_ids, 0] = torch.rand(n, device=env.device) * float(max_yaw_rad)
    buf[env_ids, 1] = torch.rand(n, device=env.device) * float(max_roll_rad)


def apply_head_sag(target: torch.Tensor, sag: torch.Tensor) -> torch.Tensor:
    """Pull head_yaw (col 7) and head_roll (col 8) position targets toward zero
    by the per-env sag (rad) - the real head servos do not reach their
    commanded angle (head_roll -25 -> -6 deg, head_yaw -64 -> -47 deg)."""
    out = target.clone()
    out[:, 7] = target[:, 7] - torch.sign(target[:, 7]) * sag[:, 0]
    out[:, 8] = target[:, 8] - torch.sign(target[:, 8]) * sag[:, 1]
    return out
